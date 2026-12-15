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

interface ConnectionsHost {
  request: typeof requestConnection;
  connect: typeof connectWithPopup;
  /** Only the cookie portal listens to browser popup completions. */
  subscribeConnected?: (refresh: () => void) => () => void;
  embedded?: {
    navigate: NavigateConnections;
    loadAvatar: (path: string, signal: AbortSignal) => Promise<Blob | null>;
    onExternalLink?: OpenExternalLink;
    keysEnabled: boolean;
  };
}

export const ConnectionsHostContext = createContext<ConnectionsHost>({
  request: requestSameOrigin,
  connect: async () => {
    throw new Error("Sign-in is not available here.");
  },
});

export const useConnectionsHost = () => useContext(ConnectionsHostContext);

export function useConnectionsRefresh(refresh: () => void) {
  const { subscribeConnected } = useConnectionsHost();
  useEffect(() => subscribeConnected?.(refresh), [subscribeConnected, refresh]);
}
