import { useEffect, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  ConnectionsHostContext,
  type ConnectionsView,
} from "./connectionsHost";
import { WorkspaceLayout } from "./ConnectionsWorkspace";
import { MatrixAccount } from "./MatrixAccount";
import { openConnectionsAddress } from "./navigation";
import { popupConnections } from "./oauthPopup";
import { errorText, getSignedInUser, requestConnection } from "./request";
import type { ConnectionsIdentity } from "./types";

const PORTAL = "/connections";
const NOTICE_KEY = "connections-notice-dismissed:admin-only";

function agentFromHash(hash: string, prefix: string): string | undefined {
  if (!hash.startsWith(prefix)) return undefined;
  // Decode only characters that can be part of an agent name; reject every other escape.
  const name = hash
    .slice(prefix.length)
    .replace(/%([\da-f]{2})/gi, (escape, hex: string) => {
      const character = String.fromCharCode(Number.parseInt(hex, 16));
      return /[\w-]/.test(character) ? character : escape;
    });
  return /^[\w-]+$/.test(name) ? name : undefined;
}

function readAddress({ pathname, hash }: URL): {
  view: ConnectionsView;
  agentName?: string;
} {
  const section = pathname.split("/")[2];
  if (section === "egress")
    return {
      view: "keys",
      agentName: agentFromHash(hash, "#egress-agent-"),
    };
  if (section === "contacts") return { view: "contacts" };
  if (section === "apps") return { view: "apps" };
  if (section === "models" || hash === "#model-accounts")
    return { view: "models" };
  const agentName = agentFromHash(hash, "#agent-");
  return agentName ? { view: "agents", agentName } : { view: "overview" };
}

function hrefFor(view: ConnectionsView, agentName?: string) {
  const agent = agentName ? encodeURIComponent(agentName) : "";
  switch (view) {
    case "keys":
      return `${PORTAL}/egress${agent ? `#egress-agent-${agent}` : ""}`;
    case "contacts":
      return `${PORTAL}/contacts`;
    case "apps":
      return `${PORTAL}/apps`;
    case "models":
      return `${PORTAL}/#model-accounts`;
    case "agents":
      return `${PORTAL}${agent ? `/#agent-${agent}` : ""}`;
    case "overview":
      return PORTAL;
  }
}

/** Persist only explicit, known portal destinations, not the host's permissive fallback routing. */
export function standaloneReturnPath(address: URL): string | undefined {
  const { origin, pathname, hash } = address;
  if (address.href !== `${origin}${pathname}${hash}`) return undefined;
  const path = pathname.replace(/\/$/, "");
  const { view, agentName } = readAddress(address);
  if (
    (path === PORTAL && (hash === "#model-accounts" || agentName)) ||
    (path === `${PORTAL}/egress` && (!hash || agentName)) ||
    (!hash &&
      ["apps", "contacts", "models"].some(
        (section) => path === `${PORTAL}/${section}`,
      ))
  )
    return hrefFor(view, agentName);
}

const navigate = (view: ConnectionsView, agentName?: string) =>
  openConnectionsAddress(hrefFor(view, agentName));

function noticeWasDismissed() {
  try {
    return window.sessionStorage.getItem(NOTICE_KEY) !== null;
  } catch {
    return false;
  }
}

/** Enter after browser sign-in; changing sections does not replace the session. */
export function StandaloneConnectionsHost() {
  const [href, setHref] = useState(window.location.href);
  const [dismissed, setDismissed] = useState(noticeWasDismissed);
  const [identity, setIdentity] = useState<ConnectionsIdentity>();
  const [error, setError] = useState<string>();
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const follow = () => setHref(window.location.href);
    window.addEventListener("popstate", follow);
    window.addEventListener("hashchange", follow);
    return () => {
      window.removeEventListener("popstate", follow);
      window.removeEventListener("hashchange", follow);
    };
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void requestConnection<ConnectionsIdentity>("/api/connections/me", signal)
      .then((next) => {
        if (signal.aborted) return;
        if (next.matrix_user_id !== getSignedInUser())
          throw new Error(
            "Your session has changed. Reload this page to sign in again.",
          );
        setIdentity(next);
      })
      .catch((cause) => {
        if (!signal.aborted)
          setError(errorText(cause, "Could not load your account."));
      });
    return () => controller.abort();
  }, [attempt]);

  const address = new URL(href);
  const notice = !dismissed &&
    address.searchParams.get("notice") === "admin-only" && (
      <Alert role="status" className="rounded-none border-x-0 border-t-0">
        <AlertDescription className="flex flex-wrap items-center justify-between gap-2">
          The dashboard is for administrators. Manage your agents' keys and
          accounts here.
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className="min-h-11"
            onClick={() => {
              setDismissed(true);
              try {
                window.sessionStorage.setItem(NOTICE_KEY, "1");
              } catch {
                // This visit still dismisses the notice when storage is blocked.
              }
            }}
          >
            Dismiss
          </Button>
        </AlertDescription>
      </Alert>
    );

  if (!identity)
    return (
      <main className="mx-auto max-w-[55rem] space-y-4 p-4 sm:p-8">
        {notice}
        {error ? (
          <Alert variant="destructive" role="alert">
            <AlertDescription>{error}</AlertDescription>
            <Button
              size="sm"
              variant="outline"
              className="mt-3"
              onClick={() => {
                setError(undefined);
                setAttempt((current) => current + 1);
              }}
            >
              Retry identity
            </Button>
          </Alert>
        ) : (
          <p role="status">Loading your account…</p>
        )}
      </main>
    );

  const backendOrigin = address.origin;
  const preferenceScope = JSON.stringify([
    backendOrigin,
    identity.matrix_user_id,
  ]);
  return (
    <main className="h-dvh">
      <ConnectionsHostContext
        value={{
          ...popupConnections,
          navigation: {
            hrefFor,
            navigate,
            keysEnabled: identity.egress_enabled,
          },
        }}
      >
        <WorkspaceLayout
          overviewEntry={<MatrixAccount />}
          key={preferenceScope}
          {...readAddress(address)}
          backendOrigin={backendOrigin}
          identity={identity}
          navigate={navigate}
          preferenceScope={preferenceScope}
          notice={notice}
          browserAction={
            identity.is_administrator && (
              <a
                className={buttonVariants({
                  variant: "ghost",
                  className:
                    "h-auto min-h-11 rounded-lg px-3 text-start whitespace-normal",
                })}
                href={identity.dashboard_url}
              >
                Dashboard
              </a>
            )
          }
        />
      </ConnectionsHostContext>
    </main>
  );
}
