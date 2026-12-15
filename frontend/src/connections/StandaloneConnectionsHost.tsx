import type { ReactNode } from "react";
import { subscribeOAuthConnected } from "@/lib/oauthCompletion";
import { ConnectionsHostContext } from "./connectionsHost";
import { connectWithPopup } from "./oauthPopup";
import { requestConnection } from "./request";

const standalone = {
  request: requestConnection,
  connect: connectWithPopup,
  subscribeConnected: subscribeOAuthConnected,
};

/** Standalone-only browser popups and cookie-session identity. */
export function StandaloneConnectionsHost({
  children,
}: {
  children: ReactNode;
}) {
  return (
    <ConnectionsHostContext value={standalone}>
      {children}
    </ConnectionsHostContext>
  );
}
