import type { ComponentProps } from "react";
import { EgressServiceRowGroup } from "./EgressServiceRowGroup";
import { ConnectionsHostContext } from "./connectionsHost";
import { popupConnections } from "./oauthPopup";

export function EgressServiceRows(
  props: ComponentProps<typeof EgressServiceRowGroup>,
) {
  return (
    <ConnectionsHostContext value={popupConnections}>
      <EgressServiceRowGroup {...props} />
    </ConnectionsHostContext>
  );
}
