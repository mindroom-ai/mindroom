import type { ComponentPropsWithoutRef } from "react";
import { useConnectionsHost, type ConnectionsView } from "./connectionsHost";
import { safeExternalLink } from "./externalLink";
import { openInPage } from "./navigation";

/** A real link in the portal, or an in-app action in Chat. */
export function ConnectionsLink({
  view,
  agentName,
  onNavigate,
  ...props
}: Pick<
  ComponentPropsWithoutRef<"a">,
  "className" | "children" | "aria-current" | "aria-label"
> & {
  view: ConnectionsView;
  agentName?: string;
  onNavigate?: () => void;
}) {
  const { navigation } = useConnectionsHost();
  if (!navigation) return null;
  const href = navigation.hrefFor?.(view, agentName);
  return href ? (
    <a {...props} href={href} onClick={openInPage} />
  ) : (
    <button
      {...props}
      type="button"
      onClick={onNavigate ?? (() => navigation.navigate(view, agentName))}
    />
  );
}

export function ConnectionsExternalLink({
  url,
  children,
  ...props
}: Pick<ComponentPropsWithoutRef<"a">, "className" | "children"> & {
  url: string;
}) {
  const { onExternalLink } = useConnectionsHost();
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
        onExternalLink ? (event) => onExternalLink(event, href) : undefined
      }
    >
      {children}
    </a>
  );
}
