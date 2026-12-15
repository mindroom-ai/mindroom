import type { ComponentProps } from "react";
import { EgressServiceRowGroup } from "./EgressServiceRowGroup";
import { StandaloneConnectionsHost } from "./StandaloneConnectionsHost";

export function EgressServiceRows(
  props: ComponentProps<typeof EgressServiceRowGroup>,
) {
  return (
    <StandaloneConnectionsHost>
      <EgressServiceRowGroup {...props} />
    </StandaloneConnectionsHost>
  );
}
