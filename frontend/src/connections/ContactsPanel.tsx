import { useEffect, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Card, CardContent } from "@/components/ui/card";
import { Button, buttonVariants } from "@/components/ui/button";
import { ConnectionsLink } from "./ConnectionsLink";
import { useConnectionsHost } from "./connectionsHost";
import { ContactCard, type ContactAction } from "./ContactCard";
import { errorText } from "./request";
import type {
  AgentState,
  ContactTerms,
  ContactView,
  ContactsPage,
} from "./types";

const contactsPath = "/api/connections/contacts";

const SECTIONS: readonly {
  title: string;
  holds: (contact: ContactView) => boolean;
}[] = [
  {
    title: "Waiting for you",
    holds: (contact) =>
      contact.status === "pending" && contact.side === "target",
  },
  { title: "Active", holds: (contact) => contact.status === "active" },
  {
    title: "Sent",
    holds: (contact) =>
      contact.status === "pending" && contact.side === "requester",
  },
  { title: "Declined", holds: (contact) => contact.status === "declined" },
];

/**
 * Whether each of the owner's agents has its accounts connected, by provider,
 * so a contact tool that needs an account the owner has not connected is
 * flagged. An agent whose state cannot be loaded is simply unknown. Each
 * agent's state loads once, not again after every change to a contact.
 */
function useConnectedAccounts(page: ContactsPage | null) {
  const { request: requestConnection } = useConnectionsHost();
  const [connected, setConnected] = useState<
    Record<string, Record<string, boolean>>
  >({});
  // Agent names hold no newline, so the joined list changes only with the agents.
  const agentNames =
    page?.agents.map((agent) => agent.agent_name).join("\n") ?? "";
  useEffect(() => {
    const controller = new AbortController();
    for (const agent_name of agentNames.split("\n").filter(Boolean))
      void requestConnection<AgentState>(
        `/api/connections/agents/${encodeURIComponent(agent_name)}/state`,
        controller.signal,
      )
        .then((state) => {
          if (!controller.signal.aborted)
            setConnected((known) => ({
              ...known,
              [agent_name]: state.connected,
            }));
        })
        .catch(() => undefined);
    return () => controller.abort();
  }, [agentNames, requestConnection]);
  return connected;
}

export function ContactsPanel({ agentName }: { agentName?: string }) {
  const { request: requestConnection } = useConnectionsHost();
  const [retry, setRetry] = useState(0);
  const [page, setPage] = useState<ContactsPage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<{
    id: string;
    action: ContactAction;
  } | null>(null);
  const operation = useRef<AbortController | null>(null);
  const alert = useRef<HTMLDivElement>(null);
  const connected = useConnectedAccounts(page);

  // An error is said at the top, so bring it into view from a card far below.
  useEffect(() => {
    if (error) alert.current?.focus();
  }, [error]);

  useEffect(() => {
    const controller = new AbortController();
    void requestConnection<ContactsPage>(contactsPath, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setPage(data);
      })
      .catch((cause) => {
        if (!controller.signal.aborted)
          setError(
            errorText(
              cause,
              "Could not load your contacts. Reload this page to try again.",
            ),
          );
      });
    return () => {
      controller.abort();
      operation.current?.abort();
    };
  }, [requestConnection, retry]);

  const act = async (
    contact: ContactView,
    action: ContactAction,
    terms: ContactTerms = {},
  ) => {
    operation.current?.abort();
    const controller = new AbortController();
    operation.current = controller;
    setBusy({ id: contact.id, action });
    setError(null);
    try {
      const next = await requestConnection<ContactsPage>(
        `${contactsPath}/${encodeURIComponent(contact.id)}/${action}`,
        controller.signal,
        "POST",
        terms,
      );
      if (!controller.signal.aborted) setPage(next);
    } catch (cause) {
      if (controller.signal.aborted) return;
      setError(errorText(cause, "Could not change this contact. Try again."));
      // A refusal often means the contact changed elsewhere, so show it as it is now.
      await requestConnection<ContactsPage>(contactsPath, controller.signal)
        .then((next) => {
          if (!controller.signal.aborted) setPage(next);
        })
        .catch(() => undefined);
    } finally {
      if (!controller.signal.aborted) setBusy(null);
    }
  };

  const agents = new Map(
    page?.agents.map((agent) => [agent.agent_name, agent]) ?? [],
  );
  const listed = page?.contacts.filter(
    (contact) =>
      !agentName ||
      (contact.you.kind === "agent" && contact.you.id === agentName),
  );
  return (
    <div className="space-y-6">
      <details className="rounded-2xl border bg-card px-4 py-3 text-sm">
        <summary className="cursor-pointer font-medium">
          How contacts work
        </summary>
        <p className="mt-2 text-muted-foreground">
          Contacts can ask your agent to act with your authority using the tools
          you approve. Rules and the judge reduce accidental sharing but are not
          a security boundary.
        </p>
      </details>
      {page && agentName && (
        <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
          {agents.has(agentName)
            ? `Contacts for ${listed?.[0]?.you.display_name ?? agentName}`
            : "This agent is unavailable."}
          <ConnectionsLink
            view="contacts"
            className={buttonVariants({ size: "sm", variant: "ghost" })}
          >
            Show all contacts
          </ConnectionsLink>
        </div>
      )}
      {error && (
        <Alert ref={alert} tabIndex={-1} variant="destructive" role="alert">
          <AlertDescription>{error}</AlertDescription>
          {!page && (
            <Button
              variant="outline"
              size="sm"
              className="mt-3"
              onClick={() => {
                setError(null);
                setRetry((value) => value + 1);
              }}
            >
              Retry contacts
            </Button>
          )}
        </Alert>
      )}
      {!page && !error && <p role="status">Loading your contacts…</p>}
      {listed?.length === 0 && (
        <Card>
          <CardContent className="pt-6 text-muted-foreground">
            {agentName
              ? "No contacts for this agent."
              : "No contacts yet. Ask your agent in your personal room to get in touch with someone."}
          </CardContent>
        </Card>
      )}
      {listed &&
        SECTIONS.map(({ title, holds }) => {
          const contacts = listed.filter(holds);
          if (contacts.length === 0) return null;
          const headingId = `contacts-${title.toLowerCase().replace(/ /g, "-")}`;
          return (
            <section
              key={title}
              aria-labelledby={headingId}
              className="space-y-3"
            >
              <h2
                id={headingId}
                className="text-lg font-semibold tracking-tight"
              >
                {title}
              </h2>
              {contacts.map((contact) => (
                <ContactCard
                  key={contact.id}
                  contact={contact}
                  agent={
                    contact.you.kind === "agent"
                      ? agents.get(contact.you.id)
                      : undefined
                  }
                  connected={
                    contact.you.kind === "agent"
                      ? connected[contact.you.id]
                      : undefined
                  }
                  busy={busy !== null}
                  // A refused change says so above while the contacts reload.
                  working={
                    busy?.id === contact.id && !error ? busy.action : null
                  }
                  onAction={(action, terms) => void act(contact, action, terms)}
                />
              ))}
            </section>
          );
        })}
    </div>
  );
}
