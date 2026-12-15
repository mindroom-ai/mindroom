import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  disconnectDescription,
  sharedAccountStatus,
  sharedAgentNote,
} from "./accountCopy";
import { ConfirmDialog } from "./ConfirmDialog";
import { servicesUsingAccount } from "./egressRowText";
import { useConnectionsHost } from "./connectionsHost";
import type { OAuthAuthorization } from "./oauthPopup";
import { errorText } from "./request";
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
  service,
  mcp,
  refreshVersion,
  onConnectionChange,
  onStatus,
}: {
  agent: AgentConnections;
  service: ConnectionService;
  mcp: McpSelectionState;
  refreshVersion: number;
  onConnectionChange: () => void;
  /** Told whether the account is connected each time its status loads. */
  onStatus?: (
    agentName: string,
    provider: string,
    status: ConnectionStatus,
  ) => void;
}) {
  const {
    request: requestConnection,
    connect: authorizeConnect,
    embedded,
  } = useConnectionsHost();
  const [status, setStatus] = useState<ConnectionStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<"connect" | "disconnect" | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [sharedOpen, setSharedOpen] = useState(false);
  const statusRequest = useRef<AbortController | null>(null);
  const operation = useRef<AbortController | null>(null);
  const basePath = `/api/connections/agents/${encodeURIComponent(agent.agent_name)}/${encodeURIComponent(service.provider)}`;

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
        setError("Could not load connection status. Try again.");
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
      if (!controller.signal.aborted) setError(errorText(cause, failure));
    } finally {
      if (!controller.signal.aborted) setBusy(null);
    }
  };

  const connect = () => {
    // A second click on Continue, while the first connect is under way, starts nothing.
    if (busy !== null) return;
    void run("connect", "Could not connect. Try again.", (signal) =>
      authorizeConnect(
        service.provider,
        () =>
          requestConnection<OAuthAuthorization>(
            `${basePath}/connect`,
            signal,
            "POST",
            {},
            { unavailableDetail: true },
          ),
        signal,
        // The saved grant cannot confirm a replacement; wait for the popup to report its own result.
        status !== null && hasExistingConnection(status)
          ? undefined
          : async () =>
              (
                await requestConnection<ConnectionStatus>(
                  `${basePath}/status`,
                  signal,
                )
              ).connected,
      ),
    );
  };

  const disconnect = () => {
    setConfirmOpen(false);
    void run("disconnect", "Could not disconnect. Try again.", (signal) =>
      requestConnection(`${basePath}/disconnect`, signal, "POST"),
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
    service.is_shared && status?.connected === true && !status.reset_required;
  const connectLabel = status?.issue ? "Reconnect" : "Connect";
  const removeLabel = status?.reset_required
    ? "Reset connection"
    : "Disconnect";
  const removeButton = (
    <Button
      size="sm"
      variant="outline"
      disabled={busy !== null}
      aria-label={`${removeLabel} for ${service.display_name}`}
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
  return (
    <>
      {tools.map((tool, index) => (
        <Fragment key={tool.name}>
          {/* The Connection and Actions cells span the service's tools, so a line
              between those tools would stop at them; only phones, where each
              row is a card, separate them. */}
          <tr
            className={`${index === 0 ? "border-t" : "max-sm:border-t"} border-border/60 ${STACKED.row} max-sm:py-2`}
          >
            <th
              scope="row"
              className={`px-5 py-3 text-left font-normal ${STACKED_CELL} max-sm:px-4 max-sm:py-1`}
            >
              <ToolName tool={tool} />
            </th>
            {index === 0 && (
              <td
                rowSpan={tools.length}
                data-label="Connection"
                className={`px-5 py-3 align-top ${STACKED_CELL} ${STACKED_LABEL} max-sm:px-4 max-sm:py-1`}
              >
                {loading ? (
                  <span
                    role="status"
                    className="flex items-center gap-2 text-sm text-muted-foreground"
                  >
                    <Loader2
                      className="h-3.5 w-3.5 animate-spin"
                      aria-hidden="true"
                    />
                    Checking connection…
                  </span>
                ) : (
                  status && (
                    <>
                      <StatusLabel
                        // Someone who cannot manage the account is told only whether it is there, and the dot says the same.
                        tone={
                          service.can_manage &&
                          (status.reset_required || status.issue)
                            ? "attention"
                            : status.connected
                              ? "set"
                              : "unset"
                        }
                      >
                        {connectionStatusLabel(
                          status,
                          service.can_manage,
                          sharedConnected,
                          agent.agent_display_name,
                        )}
                      </StatusLabel>
                      {service.can_manage &&
                        !status.reset_required &&
                        status.issue &&
                        status.issue_detail && (
                          <p className="mt-1 max-w-56 text-xs text-muted-foreground">
                            {status.issue_detail}
                          </p>
                        )}
                      {status.account_label &&
                        !sharedConnected &&
                        (service.can_manage || status.connected) && (
                          <p className="mt-1 max-w-56 break-all text-xs text-muted-foreground">
                            {status.account_label}
                          </p>
                        )}
                    </>
                  )
                )}
                {error && (
                  <Alert variant="destructive" className="mt-2 p-2">
                    <AlertDescription>{error}</AlertDescription>
                  </Alert>
                )}
              </td>
            )}
            {!embedded && (
              <td
                data-label="MCP gateway"
                className={`px-4 py-3 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1`}
              >
                <ToolExposure agent={agent} tool={tool} mcp={mcp} />
              </td>
            )}
            {index === 0 && (
              <td
                rowSpan={tools.length}
                className={`px-5 py-3 text-right align-top ${STACKED_CELL} max-sm:px-4 max-sm:py-2 max-sm:text-left`}
              >
                {!loading && !status && (
                  <Button variant="outline" onClick={() => void loadStatus()}>
                    Retry status
                  </Button>
                )}
                {!loading && status && !service.can_manage && (
                  <span className="text-xs text-muted-foreground">
                    {!status.connected && (
                      <span className="block">
                        Ask a credential manager to check this connection.
                      </span>
                    )}
                    <span>
                      {sharedAgentNote(
                        false,
                        agent.managers,
                        Array.isArray(agent.egress_services),
                      )}
                    </span>
                  </span>
                )}
                {!loading && status && service.can_manage && (
                  <div className="flex flex-wrap items-center gap-2 max-sm:justify-start sm:justify-end">
                    {status.reset_required ? (
                      removeButton
                    ) : (
                      <>
                        {status.issue === "temporarily_unavailable" && (
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={busy !== null}
                            onClick={() => void loadStatus()}
                          >
                            Retry check
                          </Button>
                        )}
                        {!status.connected &&
                          status.issue !== "temporarily_unavailable" && (
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={busy !== null || !status.can_connect}
                              aria-label={`${connectLabel} ${service.display_name}`}
                              onClick={() =>
                                service.is_shared
                                  ? setSharedOpen(true)
                                  : connect()
                              }
                            >
                              {busy === "connect"
                                ? "Connecting…"
                                : connectLabel}
                            </Button>
                          )}
                        {hasExistingConnection(status) && removeButton}
                      </>
                    )}
                    {busy === "connect" && (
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
                    {!status.connected &&
                      !status.can_connect &&
                      !status.reset_required && (
                        <p className="w-full text-sm text-muted-foreground">
                          {status.service_account
                            ? "This service uses a shared service account, so there is no account to connect here."
                            : "This service needs its OAuth client saved in the MindRoom dashboard before it can connect."}
                        </p>
                      )}
                  </div>
                )}
                <SharedAccountDialog
                  open={sharedOpen}
                  agent={agent.agent_display_name}
                  provider={service.display_name}
                  onCancel={() => setSharedOpen(false)}
                  onContinue={() => {
                    setSharedOpen(false);
                    connect();
                  }}
                />
                <ConfirmDialog
                  open={confirmOpen}
                  title={`${status?.reset_required ? "Reset" : "Disconnect"} ${service.display_name}?`}
                  description={disconnectDescription(
                    service.display_name,
                    agent.agent_display_name,
                    dependents,
                  )}
                  confirmLabel={removeLabel}
                  onCancel={() => setConfirmOpen(false)}
                  onConfirm={disconnect}
                />
              </td>
            )}
          </tr>
        </Fragment>
      ))}
    </>
  );
}
