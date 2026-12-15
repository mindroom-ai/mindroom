import type { ComponentPropsWithoutRef, ReactNode } from "react";
import { useConnectionsHost } from "./connectionsHost";
import { safeExternalLink } from "./externalLink";
import { openInPage } from "./navigation";

export function ConnectionsLink({
  view,
  agentName,
  className,
  children,
}: {
  view: "agents" | "keys";
  agentName?: string;
  className?: string;
  children: ReactNode;
}) {
  const { embedded } = useConnectionsHost();
  if (embedded) {
    if (view === "keys" && !embedded.keysEnabled) return null;
    return (
      <button
        type="button"
        className={className}
        onClick={() => embedded.navigate(view, agentName)}
      >
        {children}
      </button>
    );
  }
  const href =
    view === "keys"
      ? `/connections/egress${agentName ? `#egress-agent-${agentName}` : ""}`
      : "/connections";
  return (
    <a href={href} onClick={openInPage} className={className}>
      {children}
    </a>
  );
}

export function ConnectionsExternalLink({
  url,
  children,
  ...props
}: Pick<ComponentPropsWithoutRef<"a">, "className" | "children"> & {
  url: string;
}) {
  const { embedded } = useConnectionsHost();
  const href = safeExternalLink(url);
  if (!href)
    return (
      <span className="text-sm text-muted-foreground">
        Browser link unavailable
      </span>
    );
  return (
    <a
      {...props}
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      onClick={
        embedded?.onExternalLink
          ? (event) => embedded.onExternalLink?.(event, href)
          : undefined
      }
    >
      {children}
    </a>
  );
}
