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
  sharedAccountStatus,
  sharedAgentNote,
} from "./accountCopy";
import { ConnectionGrantRow } from "./ConnectionGrantRow";
import { ConfirmDialog } from "./ConfirmDialog";
import { servicesUsingAccount } from "./egressRowText";
import { useConnectionsHost } from "./connectionsHost";
import type { OAuthAuthorization } from "./oauthPopup";
import { PreconditionFailedError } from "./request";
import { SharedAccountDialog } from "./SharedAccountDialog";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import { StatusLabel, ToolName, ToolExposure } from "./ToolRow";
import type {
  AgentConnections,
  ConnectionIssue,
  ConnectionService,
  ConnectionStatus,
} from "./types";
import type { McpSelectionState } from "./useMcpSelection";

const STATUS_CHIP = {
  set: "border-transparent bg-emerald-500/12 text-emerald-800 dark:text-emerald-300",
  attention:
    "border-transparent bg-amber-500/12 text-amber-800 dark:text-amber-300",
  unset: "bg-muted text-muted-foreground",
} as const;

const ISSUE_LABEL: Record<ConnectionIssue, string> = {
  temporarily_unavailable: "Check unavailable",
  reauth_required: "Reconnect required",
  destination_mismatch: "Destination unavailable",
};

export function hasExistingConnection(status: ConnectionStatus): boolean {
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
  sharedConnected: boolean,
  agentName: string,
): string {
  if (sharedConnected)
    return sharedAccountStatus(status.account_label, agentName);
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
  inspectOnly,
  mcp,
  refreshVersion,
  onConnectionChange,
  onStatus,
}: {
  agent: AgentConnections;
  agentLabel: string;
  service: ConnectionService;
  byService: boolean;
  inspectOnly: boolean;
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
    embedded,
  } = useConnectionsHost();
  const [status, setStatus] = useState<ConnectionStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState<"connect" | "disconnect" | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [sharedOpen, setSharedOpen] = useState(false);
  const statusRequest = useRef<AbortController | null>(null);
  const operation = useRef<AbortController | null>(null);
  const basePath = `/api/connections/agents/${encodeURIComponent(agent.agent_name)}/${encodeURIComponent(service.provider)}`;

  const scope = service.account_scope;
  const body = scope ? { expected_account_scope: scope } : {};
  const audience = accountAudience(scope, agentLabel);
  const consentAudience = accountSignInAudience(audience, scope === "user");
  const staleStatus = accountScopeChanged(service, status);
  const needsReview = scope ? scope !== "user_agent" : service.is_shared;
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

  /** Runs connect or disconnect; one abandoned by leaving the page or by Cancel changes nothing. */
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
      if (!controller.signal.aborted) onConnectionChange();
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
        signal,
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
          ...(consentAudience ? { audience: consentAudience } : {}),
        },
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

  if (inspectOnly) return null;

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
    (embedded && sharedConnected
      ? "Connected"
      : connectionStatusLabel(
          status,
          service.can_manage,
          sharedConnected,
          agentLabel,
        ));
  const connectLabel = status?.issue ? "Reconnect" : "Connect";
  const removeLabel = status?.reset_required
    ? "Reset connection"
    : "Disconnect";
  const tone =
    service.can_manage && (status?.reset_required || status?.issue)
      ? "attention"
      : status?.connected
        ? "set"
        : "unset";
  const actionStyle = embedded
    ? "h-auto min-h-11 whitespace-normal @2xl:min-h-9"
    : undefined;
  const actionName = (action: string, verbUsesFor = false) =>
    embedded
      ? `${action} ${service.display_name} for ${agentLabel}`
      : `${action}${verbUsesFor ? " for" : ""} ${service.display_name}`;
  const removeButton = (
    <Button
      size="sm"
      variant="outline"
      className={actionStyle}
      disabled={busy !== null}
      aria-label={actionName(removeLabel, true)}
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
    <div className="min-w-0 wrap-anywhere">
      {loading ? (
        <span
          role="status"
          className="flex items-center gap-2 text-sm text-muted-foreground"
        >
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
            {embedded ? (
              <Badge
                variant="outline"
                className={`whitespace-normal ${STATUS_CHIP[tone]}`}
              >
                {label}
              </Badge>
            ) : (
              <StatusLabel tone={tone}>{label}</StatusLabel>
            )}
            {service.can_manage &&
              !status.reset_required &&
              status.issue &&
              status.issue_detail && (
                <p className="mt-1 max-w-xs text-xs text-muted-foreground">
                  {status.issue_detail}
                </p>
              )}
            {status.account_label &&
              (!sharedConnected || embedded) &&
              (service.can_manage || status.connected) && (
                <p className="mt-1 text-xs text-muted-foreground">
                  {status.account_label}
                </p>
              )}
            {!status.service_account &&
              (audience || (embedded && sharedConnected)) && (
                <p className="mt-1 text-xs text-muted-foreground">
                  {audience ?? `Shared with everyone using ${agentLabel}.`}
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
        aria-label={embedded ? actionName("Retry status for") : undefined}
        onClick={() => void loadStatus()}
      >
        Retry status
      </Button>
    ) : !service.can_manage ? (
      <span className="text-xs text-muted-foreground">
        {!status.connected && (
          <span className="block">
            Ask a credential manager to check this connection.
          </span>
        )}
        <span>
          {scope === "unscoped"
            ? "Only authorized credential managers can change this installation-wide account."
            : embedded
              ? `Only ${formatList(agent.managers) || "administrators"} can change this shared account.`
              : sharedAgentNote(
                  false,
                  agent.managers,
                  Array.isArray(agent.egress_services),
                )}
        </span>
      </span>
    ) : (
      <div
        className={`flex flex-wrap items-center gap-2 ${embedded ? "@2xl:justify-end" : "sm:justify-end"}`}
      >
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
                aria-label={
                  embedded ? actionName("Retry check for") : undefined
                }
                onClick={() => void loadStatus()}
              >
                Retry check
              </Button>
            )}
            {!status.connected &&
              status.issue !== "temporarily_unavailable" && (
                <Button
                  size="sm"
                  variant={embedded ? "secondary" : "outline"}
                  className={
                    embedded
                      ? `${actionStyle} bg-primary/10 text-primary hover:bg-primary/20`
                      : undefined
                  }
                  disabled={busy !== null || !status.can_connect}
                  aria-label={actionName(connectLabel)}
                  onClick={() =>
                    needsReview ? setSharedOpen(true) : connect()
                  }
                >
                  {busy === "connect" ? "Connecting…" : connectLabel}
                </Button>
              )}
            {hasExistingConnection(status) && removeButton}
          </>
        )}
        {!embedded && busy === "connect" && (
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              operation.current?.abort();
              setBusy(null);
            }}
          >
            Cancel
          </Button>
        )}
        {!status.connected && !status.can_connect && !status.reset_required && (
          <p className="w-full text-xs text-muted-foreground">
            {status.service_account
              ? "This service uses a shared service account, so there is no account to connect here."
              : "This service needs its OAuth client saved in the MindRoom dashboard before it can connect."}
          </p>
        )}
      </div>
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
  if (embedded)
    return (
      <ConnectionGrantRow
        agent={agent}
        agentLabel={agentLabel}
        byService={byService}
        service={service}
        serviceAccount={
          loading || staleStatus ? undefined : status?.service_account
        }
        tools={tools}
        mcp={mcp}
        details={details}
        actions={actions}
      >
        {dialogs}
      </ConnectionGrantRow>
    );
  const cell = `px-5 py-3 ${STACKED_CELL} max-sm:px-4 max-sm:py-1`;
  return (
    <>
      {tools.map((tool, index) => (
        <tr
          key={tool.name}
          role="row"
          className={`${index === 0 ? "border-t" : "max-sm:border-t"} border-border/60 ${STACKED.row} max-sm:py-2`}
        >
          <th
            scope="row"
            role="rowheader"
            className={`text-start font-normal ${cell}`}
          >
            <ToolName tool={tool} />
          </th>
          {index === 0 && (
            <td
              role="cell"
              rowSpan={tools.length}
              data-label="Connection"
              className={`${cell} align-top ${STACKED_LABEL}`}
            >
              {details}
            </td>
          )}
          <td
            data-label="MCP gateway"
            className={`px-4 py-3 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1`}
          >
            <ToolExposure agent={agent} tool={tool} mcp={mcp} />
          </td>
          {index === 0 && (
            <td
              role="cell"
              rowSpan={tools.length}
              className={`${cell} text-end align-top max-sm:py-2 max-sm:text-start`}
            >
              {actions}
              {dialogs}
            </td>
          )}
        </tr>
      ))}
    </>
  );
}
