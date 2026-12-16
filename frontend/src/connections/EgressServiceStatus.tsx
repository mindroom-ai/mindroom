import {
  accountAudience,
  personalAccountRefusal,
  personalSandboxRefusal,
} from "./accountCopy";
import {
  refusedReadOnly,
  type RowAgent,
  type ServiceEditing,
  sharesAccount,
  statusLabel,
} from "./egressRowText";
import { StatusLabel } from "./ToolRow";
import type { EgressCredentialService } from "./types";

/** The row's status and the notes about the account it uses, in the order they are shown. */
export function ServiceStatus({
  service,
  agent,
  serviceEditing,
}: {
  service: EgressCredentialService;
  agent: RowAgent;
  serviceEditing: ServiceEditing;
}) {
  const oauth = service.oauth;
  const sourceLabel = serviceEditing.labels?.[service.source];
  // Once a key is saved there is nothing left to ask for, so the hint goes.
  const refusalShown =
    oauth?.unavailable_reason === "shared_sandbox" && !service.key_configured;
  return (
    <>
      <StatusLabel
        tone={
          (oauth?.reset_required && !service.configured) ||
          refusedReadOnly(service)
            ? "attention"
            : service.configured
              ? "set"
              : "unset"
        }
      >
        {statusLabel(service)}
      </StatusLabel>
      {/* Also beside an account only its tools use: the one Agent Keys would use once allowed. */}
      {service.active_source !== "key" && oauth?.account_label && (
        <span className="text-xs wrap-anywhere">{oauth.account_label}</span>
      )}
      {/* The level is a choice only where the service offers read only, but a read-only account says so anywhere. */}
      {service.active_source === "oauth" &&
        (service.read_only_supported || oauth?.reuse_access === "read") && (
          <span className="text-xs text-muted-foreground">
            {oauth?.reuse_access === "read" ? "Read only" : "Read and write"}
          </span>
        )}
      {service.active_source === "oauth" &&
        (service.account_scope || sharesAccount(agent, oauth)) && (
          <span className="text-xs text-muted-foreground">
            {accountAudience(service.account_scope, agent.displayName) ??
              `Shared with everyone using ${agent.displayName}`}
          </span>
        )}
      {service.active_source === "key" && oauth?.connected && (
        <span className="text-xs text-muted-foreground">
          Your connected {oauth.display_name} account is kept for other
          services.
        </span>
      )}
      {sourceLabel && (
        <span className="text-xs text-muted-foreground">{sourceLabel}</span>
      )}
      {/* A service account serves the provider's tools, but the broker never injects it. */}
      {oauth?.service_account && service.active_source !== "key" && (
        <span className="text-xs text-muted-foreground">
          Agent Keys cannot use the shared service account, so{" "}
          {service.active_source === "oauth"
            ? "this uses the account connected earlier."
            : oauth.connected
              ? "this service needs a key or the account connected earlier."
              : "this service needs a key."}
        </span>
      )}
      {refusalShown && (
        <span className="text-xs text-muted-foreground">
          {agent.shared
            ? personalAccountRefusal(
                oauth.display_name,
                service.can_manage,
                agent.managers ?? [],
              )
            : personalSandboxRefusal(oauth.display_name)}
        </span>
      )}
      {oauth?.shared_worker_opt_in && (
        <span className="text-xs text-amber-600 dark:text-amber-400">
          Everyone using this agent can act with the connected account until its
          access expires
        </span>
      )}
    </>
  );
}
