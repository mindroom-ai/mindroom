import { createElement, useState } from "react";
import { PortalContainerContext } from "@/components/ui/portal-scope";
import {
  ConnectionsWorkspace as Workspace,
  type ConnectionsWorkspaceProps,
} from "./ConnectionsWorkspace.js";

export type {
  MatrixAccountStatus,
  MatrixAccountText,
} from "./MatrixAccount.js";
export type { AgentDeviceHost } from "./connectionsHost.js";
export type {
  ConnectionsWorkspaceProps,
  ConnectionsIdentity,
  ConnectionsView,
} from "./ConnectionsWorkspace.js";

/** The embedded entry, independent of the portal document and its dashboard styles. */
export function ConnectionsWorkspace(props: ConnectionsWorkspaceProps) {
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  return createElement(
    "div",
    { className: "mr-connections-root" },
    createElement(
      PortalContainerContext.Provider,
      { value: container },
      createElement(Workspace, props),
    ),
    createElement("div", {
      ref: setContainer,
      "data-connections-overlays": "",
    }),
  );
}
