import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { ConnectionsExternalLink } from "./ConnectionsLink";
import { ConfirmDialog } from "./ConfirmDialog";
import {
  ALWAYS_OFFERED,
  ConfiguredRules,
  ContactTermsForm,
  ToolReach,
  type TermsDraft,
} from "./ContactTermsForm";
import type {
  ContactAgent,
  ContactPartyView,
  ContactTerms,
  ContactView,
} from "./types";

export type ContactAction = "accept" | "decline" | "update" | "remove";

type Dialog = ContactAction | null;

const WORKING: Record<ContactAction, string> = {
  accept: "Accepting…",
  decline: "Declining…",
  update: "Saving…",
  remove: "Removing…",
};

function DateValue({ value }: { value: string }) {
  const date = new Date(value);
  return <time dateTime={date.toISOString()}>{date.toLocaleDateString()}</time>;
}

/** Who a party is, naming an agent's owner, since the other side chooses its agent's name. */
function partyLine(party: ContactPartyView): string {
  if (party.kind === "remote_agent")
    return `${party.id}, an agent of another MindRoom deployment`;
  return party.kind === "agent"
    ? `${party.id}, the agent of ${party.owner}`
    : `${party.id}, in person`;
}

/** The tools an owner can choose, as the contact offers them now. */
function chosenTools(contact: ContactView): string[] {
  return (contact.effective_tools ?? []).filter(
    (tool) => tool !== "matrix_message",
  );
}

/** Only what the owner changed, so an unchanged field keeps what is set. */
function changedTerms(contact: ContactView, draft: TermsDraft): ContactTerms {
  const terms: ContactTerms = {};
  if (draft.rules !== (contact.rules ?? "")) terms.rules = draft.rules;
  const before = chosenTools(contact);
  if (
    draft.tools.length !== before.length ||
    draft.tools.some((tool) => !before.includes(tool))
  )
    terms.tools = draft.tools;
  return terms;
}

/** Who answers for the other side: its owner, or for another deployment's agent, that agent's unknown owner. */
function otherOwner(contact: ContactView): string {
  return contact.other.owner ?? `the owner of ${contact.other.id}`;
}

function sentenceStart(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function statusLine(contact: ContactView): string | null {
  if (contact.status === "pending" && contact.side === "requester")
    return `Waiting for ${otherOwner(contact)} to answer.`;
  if (contact.status !== "declined") return null;
  if (contact.side === "target")
    return "You declined. Remove it to let either of you ask again.";
  return contact.other.kind === "remote_agent"
    ? `${sentenceStart(otherOwner(contact))} declined. Remove it to ask again; their side refuses until they remove their decline.`
    : `${sentenceStart(otherOwner(contact))} declined. They can remove it to let you ask again.`;
}

/** Your side's rules, tools, and judge, as a contact turn uses them now. */
function YourTerms({
  contact,
  agent,
  connected,
}: {
  contact: ContactView;
  agent: ContactAgent | undefined;
  connected: Record<string, boolean> | undefined;
}) {
  if (contact.you.kind === "person")
    return (
      <p className="text-sm text-muted-foreground">
        You talk in the contact room yourself, so no rules or tools apply to
        your side.
      </p>
    );
  if (!agent || contact.effective_tools === null)
    return (
      <p className="text-sm text-muted-foreground">
        {contact.status === "pending" && contact.side === "target"
          ? `Contacts are off for ${contact.you.display_name}, so this request cannot be accepted until they are on again; you can still decline it.`
          : `Contacts are off for ${contact.you.display_name}, so its rules and tools cannot be shown or changed.`}
      </p>
    );
  const choices = new Map(
    agent.tool_choices.map((choice) => [choice.name, choice]),
  );
  return (
    <div className="grid gap-4 text-sm sm:grid-cols-2">
      <div className="space-y-2">
        <h4 className="font-medium">Rules</h4>
        <ConfiguredRules rules={agent.configured_rules} />
        {contact.rules ? (
          <div className="space-y-1">
            <p className="text-xs font-medium text-muted-foreground">
              Yours for this contact
            </p>
            <p className="whitespace-pre-wrap">{contact.rules}</p>
          </div>
        ) : (
          <p className="text-muted-foreground">
            You set no rules of your own for this contact.
          </p>
        )}
        <p className="text-muted-foreground">
          {agent.judged
            ? "A judge checks each message against these rules before it is sent."
            : "No judge checks messages; the rules only guide your agent."}
        </p>
      </div>
      <div className="space-y-2">
        <h4 className="font-medium">Tools</h4>
        <ul className="space-y-1.5">
          {chosenTools(contact).map((tool) => {
            const choice = choices.get(tool);
            return (
              <li key={tool}>
                <span className="block">{choice?.display_name ?? tool}</span>
                {choice && (
                  <ToolReach
                    choice={choice}
                    agentName={agent.agent_name}
                    connected={
                      choice.provider ? connected?.[choice.provider] : undefined
                    }
                  />
                )}
              </li>
            );
          })}
          <li>
            <span className="block">Matrix Message</span>
            <span className="block text-xs text-muted-foreground">
              {ALWAYS_OFFERED}
            </span>
          </li>
        </ul>
      </div>
    </div>
  );
}

/**
 * One contact with the actions its owner can take: accept or decline a
 * request to them, change their side's terms, withdraw a request they sent,
 * and remove a contact or a request they declined.
 */
export function ContactCard({
  contact,
  agent,
  connected,
  busy,
  working,
  onAction,
}: {
  contact: ContactView;
  agent: ContactAgent | undefined;
  connected: Record<string, boolean> | undefined;
  /** A change to any contact is running, so none can start. */
  busy: boolean;
  /** The change to this contact that is running. */
  working: ContactAction | null;
  onAction: (action: ContactAction, terms?: ContactTerms) => void;
}) {
  const [dialog, setDialog] = useState<Dialog>(null);
  const [draft, setDraft] = useState<TermsDraft>({ rules: "", tools: [] });
  const titleId = `contact-${contact.id}`;
  const editable =
    contact.you.kind === "agent" &&
    agent !== undefined &&
    contact.effective_tools !== null;
  const open = (next: Dialog) => {
    setDraft({ rules: contact.rules ?? "", tools: chosenTools(contact) });
    setDialog(next);
  };
  const confirm = (action: ContactAction) => {
    setDialog(null);
    if (action === "accept" || action === "update") {
      const terms = changedTerms(contact, draft);
      if (action === "update" && Object.keys(terms).length === 0) return;
      onAction(action, terms);
    } else onAction(action);
  };
  const pending = contact.status === "pending";
  const askedYou = pending && contact.side === "target";
  // An agent whose contacts are off cannot open a contact room, so its request can only be declined.
  const canAccept = askedYou && (contact.you.kind === "person" || editable);
  const canRemove =
    contact.status === "active" ||
    (pending && contact.side === "requester") ||
    (contact.status === "declined" &&
      (contact.side === "target" || contact.other.kind === "remote_agent"));
  const status = statusLine(contact);
  const removeCopy =
    contact.status === "active"
      ? {
          title: "Remove this contact?",
          description:
            "The agents in this contact leave its room. If you joined it, you keep the room and its history; otherwise your invitation is withdrawn.",
          label: "Remove…",
        }
      : pending
        ? {
            title: "Withdraw this request?",
            description: `${sentenceStart(otherOwner(contact))} is no longer asked.`,
            label: "Withdraw…",
          }
        : {
            title: "Remove the declined request?",
            description:
              contact.side === "requester"
                ? "You can then ask again, though their side refuses until they remove their decline."
                : "Either of you can then ask again.",
            label: "Remove…",
          };
  const form = agent && (
    <ContactTermsForm
      agent={agent}
      draft={draft}
      connected={connected}
      onChange={setDraft}
    />
  );
  return (
    <Card role="article" aria-labelledby={titleId}>
      <CardContent className="space-y-4 pt-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <h3 id={titleId} className="break-words text-lg font-semibold">
              {contact.other.display_name}
            </h3>
            <p className="wrap-anywhere text-sm text-muted-foreground">
              {partyLine(contact.other)}
            </p>
            <p className="text-sm">
              {contact.you.kind === "agent"
                ? `With your agent ${contact.you.display_name}`
                : "With you in person"}
              {contact.requested_at && (
                <>
                  {" · Asked "}
                  <DateValue value={contact.requested_at} />
                </>
              )}
              {contact.decided_at && (
                <>
                  {contact.status === "active"
                    ? " · Active since "
                    : " · Declined "}
                  <DateValue value={contact.decided_at} />
                </>
              )}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {contact.room_id && (
              <Button asChild variant="outline" size="sm">
                <ConnectionsExternalLink
                  url={`https://matrix.to/#/${encodeURIComponent(contact.room_id)}`}
                >
                  Open room
                </ConnectionsExternalLink>
              </Button>
            )}
            {canAccept && (
              <Button size="sm" disabled={busy} onClick={() => open("accept")}>
                Accept…
              </Button>
            )}
            {askedYou && (
              <Button
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() => open("decline")}
              >
                Decline…
              </Button>
            )}
            {editable && !askedYou && contact.status !== "declined" && (
              <Button
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() => open("update")}
              >
                Edit…
              </Button>
            )}
            {canRemove && (
              <Button
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() => open("remove")}
              >
                {removeCopy.label}
              </Button>
            )}
          </div>
        </div>
        <blockquote className="border-l-2 pl-3 text-sm italic text-muted-foreground">
          {contact.reason}
        </blockquote>
        {working && (
          <p role="status" className="text-sm text-muted-foreground">
            {WORKING[working]}
          </p>
        )}
        {status && <p className="text-sm">{status}</p>}
        {contact.status !== "declined" && (
          <YourTerms contact={contact} agent={agent} connected={connected} />
        )}
      </CardContent>
      <ConfirmDialog
        open={dialog === "accept"}
        title={`Accept ${contact.other.display_name}?`}
        description={
          contact.you.kind === "agent"
            ? `${contact.you.display_name} and ${contact.other.display_name} get a shared room to talk in. The other side can start turns of your agent there, with your authority and the tools you choose below.`
            : `You and ${contact.other.display_name} get a shared room to talk in.`
        }
        confirmLabel="Accept"
        destructive={false}
        onCancel={() => setDialog(null)}
        onConfirm={() => confirm("accept")}
      >
        {contact.you.kind === "agent" && form}
      </ConfirmDialog>
      <ConfirmDialog
        open={dialog === "update"}
        title="Change your rules and tools"
        description="Changes apply from your agent's next turn in this contact."
        confirmLabel="Save"
        destructive={false}
        onCancel={() => setDialog(null)}
        onConfirm={() => confirm("update")}
      >
        {form}
      </ConfirmDialog>
      <ConfirmDialog
        open={dialog === "decline"}
        title="Decline this request?"
        description="Neither of you can ask again until you remove the declined request."
        confirmLabel="Decline"
        onCancel={() => setDialog(null)}
        onConfirm={() => confirm("decline")}
      />
      <ConfirmDialog
        open={dialog === "remove"}
        title={removeCopy.title}
        description={removeCopy.description}
        confirmLabel={removeCopy.label.replace("…", "")}
        onCancel={() => setDialog(null)}
        onConfirm={() => confirm("remove")}
      />
    </Card>
  );
}
