import { createContext, useContext, useEffect, type MouseEvent } from "react";
import type { connectWithPopup } from "./oauthPopup";
import { requestSameOrigin, type requestConnection } from "./request";

export type ConnectionsView =
  "overview" | "agents" | "models" | "keys" | "contacts" | "apps";
export type NavigateConnections = (
  view: ConnectionsView,
  agentName?: string,
) => void;
export type OpenExternalLink = (
  event: MouseEvent<HTMLAnchorElement>,
  url: string,
) => void;

export interface ConnectionConsentDetails {
  agentName: string;
  serviceName: string;
  audience?: string;
  focusOwner?: HTMLButtonElement | null;
}

/**
 * Chat can omit a hard caller signal when the workspace owns settlement.
 * In that case pendingScope still cancels the initiating action before submission.
 */
export type ConnectAccount = (
  ...args: [
    ...Parameters<typeof connectWithPopup>,
    details?: ConnectionConsentDetails,
    pendingScope?: AbortSignal,
    prepare?: () => Promise<void>,
  ]
) => ReturnType<typeof connectWithPopup>;

/** What only the signed-in Matrix client can do for an agent's device on this account. */
export interface AgentDeviceHost {
  /** Whether this client can verify a device now; otherwise open its setup and resolve false. */
  prepare: (signal: AbortSignal) => Promise<boolean>;
  isVerified: (deviceId: string, fingerprint: string) => Promise<boolean>;
  /** Verify only if the homeserver lists the device with this fingerprint; reject otherwise. */
  verify: (deviceId: string, fingerprint: string) => Promise<void>;
  /** This client's room keys as Matrix key exports, each small enough for one upload. */
  exportRoomKeys: () => Promise<{ key_file: string; passphrase: string }[]>;
}

interface ConnectionsHost {
  request: typeof requestConnection;
  connect: ConnectAccount;
  agentDevice?: AgentDeviceHost;
  /** Refresh panels after a popup completion or workspace-owned exchange. */
  subscribeConnected?: (refresh: () => void) => () => void;
  authFlow: "popup" | "return-code";
  loadAvatar?: (path: string, signal: AbortSignal) => Promise<Blob | null>;
  onExternalLink?: OpenExternalLink;
  navigation?: {
    navigate: NavigateConnections;
    hrefFor?: (view: ConnectionsView, agentName?: string) => string;
    keysEnabled: boolean;
  };
}

export const ConnectionsHostContext = createContext<ConnectionsHost>({
  request: requestSameOrigin,
  authFlow: "popup",
  connect: async () => {
    throw new Error("Sign-in is not available here.");
  },
});

export const useConnectionsHost = () => useContext(ConnectionsHostContext);

export function useConnectionsRefresh(refresh: () => void) {
  const { subscribeConnected } = useConnectionsHost();
  useEffect(() => subscribeConnected?.(refresh), [subscribeConnected, refresh]);
}
