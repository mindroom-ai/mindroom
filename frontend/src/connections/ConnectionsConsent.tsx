import { useId, useLayoutEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type {
  ConnectAccount,
  ConnectionConsentDetails,
  OpenExternalLink,
} from "./connectionsHost";
import { listenForConnectionsReceipt } from "./connectionsReceipt";
import { safeExternalLink } from "./externalLink";
import {
  errorText,
  PreconditionFailedError,
  type requestConnection,
} from "./request";

interface Completion {
  connected: string[];
  skipped: { provider: string; reason: string }[];
  missing_capabilities: string[];
}

type Panel =
  | { kind: "starting" | "submitting" }
  | {
      kind: "ready";
      href: string;
      launched: boolean;
      automatic: boolean;
      launch: (sameBrowser: boolean) => void;
      submit: (receipt: string) => void;
    }
  | { kind: "failed"; message: string; retry?: () => void }
  | { kind: "result"; result: Completion };

const CANCELLED = "Authorization was cancelled.";
const START_FAILED = "Could not start the connection. Try again.";
const COMPLETE_FAILED =
  "Could not confirm the connection. Check connection status before trying again.";
const isTextList = (values: unknown) =>
  Array.isArray(values) && values.every((value) => typeof value === "string");

// Hide returns to Resume. Exits return to the opener until submission, then to
// the section heading because refresh can remove the row. Keep other focus intact.
function restoreFocus(
  owner: HTMLElement | null | undefined,
  heading: HTMLElement | null | undefined,
  from?: HTMLElement,
) {
  const doc = (owner ?? heading)?.ownerDocument;
  const unclaimed = () =>
    doc && (doc.activeElement === doc.body || doc.activeElement === from);
  if (!unclaimed()) return;
  if (owner?.isConnected) owner.focus();
  if (heading !== owner && unclaimed()) heading?.focus();
}

/** A deliberate browser handoff for Chat; standalone keeps the existing popup. */
export function useConnectionsConsent(
  request: typeof requestConnection,
  onExternalLink?: OpenExternalLink,
  heading?: RefObject<HTMLHeadingElement | null>,
  onSettled?: () => void,
) {
  const [panel, setPanel] = useState<Panel | null>(null);
  const [details, setDetails] = useState<ConnectionConsentDetails>();
  const [hidden, setHidden] = useState(false);
  const [draft, setDraft] = useState("");
  const cancelActive = useRef<(() => void) | null>(null);
  const resume = useRef<HTMLButtonElement>(null);
  const cancelSignIn = useRef<HTMLButtonElement>(null);
  const returnTo = useRef<HTMLElement | null>(null);
  const codeId = useId();
  const instructionsId = `${codeId}-instructions`;

  useLayoutEffect(() => {
    // Hosts key the workspace by scope; also discard drafts if its request changes in place.
    returnTo.current = null;
    setPanel(null);
    setDraft("");
    return () => cancelActive.current?.();
  }, [request]);

  // A hidden receipt may move focus only from the button it removes.
  const focusBeforeRemoving = (button: HTMLButtonElement | null) => {
    if (button && button.ownerDocument.activeElement === button)
      heading?.current?.focus();
  };

  const close = (event?: Event) => {
    if (event?.type === "abort") returnTo.current = null;
    cancelActive.current?.();
    setDraft("");
    setPanel(null);
  };

  const connect: ConnectAccount = async (
    provider,
    authorize,
    signal,
    _confirmConnected,
    consentDetails,
    pendingScope,
    prepare,
  ) => {
    if (signal?.aborted || pendingScope?.aborted) throw new Error(CANCELLED);
    if (cancelActive.current)
      throw new Error(
        "Resume or cancel the sign-in already in progress first.",
      );
    returnTo.current = consentDetails?.focusOwner ?? heading?.current ?? null;
    setDetails(consentDetails);
    setHidden(false);
    return new Promise<void>((resolve, reject) => {
      const controller = new AbortController();
      let starting = false;
      let stopListening: (() => void) | undefined;
      const detach = () => {
        stopListening?.();
        signal?.removeEventListener("abort", close);
        pendingScope?.removeEventListener("abort", close);
        cancelActive.current = null;
      };
      cancelActive.current = () => {
        detach();
        controller.abort();
        reject(new Error(CANCELLED));
      };
      signal?.addEventListener("abort", close, { once: true });

      const settle = () => {
        if (!signal) onSettled?.();
        resolve();
      };

      const fail = (cause: unknown, fallback: string, retry?: () => void) => {
        if (controller.signal.aborted) return;
        const stale = cause instanceof PreconditionFailedError;
        setPanel({
          kind: "failed",
          message: errorText(cause, fallback),
          retry: stale ? undefined : retry,
        });
        if (retry && !stale) return;
        detach();
        if (stale) reject(cause);
        else settle(); // Refresh status; the warning stays in the dialog.
      };
      const start = async () => {
        if (controller.signal.aborted || starting) return;
        if (pendingScope?.aborted) {
          close();
          return;
        }
        pendingScope?.addEventListener("abort", close, { once: true });
        starting = true;
        setDraft("");
        setPanel({ kind: "starting" });
        try {
          // The caller owns the start request. A local cancel still discards its answer.
          const data = await authorize();
          if (controller.signal.aborted) return;
          if (!data) throw new Error(START_FAILED);
          const href = safeExternalLink(data.auth_url);
          const completion = safeExternalLink(data.completion_origin);
          const { provider: issuedProvider, flow_id, completion_secret } = data;
          if (
            typeof issuedProvider !== "string" ||
            !issuedProvider ||
            (provider !== null && provider !== issuedProvider) ||
            typeof flow_id !== "string" ||
            !flow_id ||
            typeof completion_secret !== "string" ||
            !completion_secret ||
            !href ||
            !completion ||
            completion !== `${new URL(completion).origin}/` ||
            href.includes(completion_secret)
          )
            throw new Error(START_FAILED);

          let submitted = false;
          const submit = async (receipt: string) => {
            if (!receipt || submitted || controller.signal.aborted) return;
            submitted = true;
            returnTo.current = heading?.current ?? null;
            // Leaving the action can abandon sign-in, not an exchange already submitted.
            pendingScope?.removeEventListener("abort", close);
            stopListening?.();
            stopListening = undefined;
            setDraft("");
            focusBeforeRemoving(cancelSignIn.current);
            setPanel({ kind: "submitting" });
            try {
              const result = await request<Completion>(
                "/api/connections/oauth/complete",
                controller.signal,
                "POST",
                {
                  provider: issuedProvider,
                  flow_id,
                  completion_secret,
                  receipt,
                },
                {
                  forbidden:
                    "You no longer have permission to connect this account.",
                  forbiddenDetail: true,
                  notFound:
                    "This return code is invalid, expired, or already used. Check connection status before trying again.",
                },
              );
              if (controller.signal.aborted) return;
              if (
                !result ||
                !isTextList(result.connected) ||
                !isTextList(result.missing_capabilities) ||
                !Array.isArray(result.skipped) ||
                !result.skipped.every(
                  (item) =>
                    typeof item?.provider === "string" &&
                    typeof item.reason === "string",
                )
              )
                throw new Error(COMPLETE_FAILED);
              const showDetails =
                !result.connected.length ||
                result.skipped.length ||
                result.missing_capabilities.length;
              detach();
              if (!showDetails) focusBeforeRemoving(resume.current);
              setPanel(showDetails ? { kind: "result", result } : null);
              settle();
            } catch (cause) {
              fail(cause, COMPLETE_FAILED);
            }
          };
          let launched = false;
          const ready: Extract<Panel, { kind: "ready" }> = {
            kind: "ready",
            href,
            launched: false,
            automatic: false,
            submit,
            launch(sameBrowser) {
              if (launched || submitted || controller.signal.aborted) return;
              launched = true;
              if (sameBrowser)
                stopListening = listenForConnectionsReceipt(
                  new URL(completion).origin,
                  flow_id,
                  submit,
                );
              setPanel({
                ...ready,
                launched,
                automatic: Boolean(stopListening),
              });
            },
          };
          setPanel(ready);
        } catch (cause) {
          fail(cause, START_FAILED, () => void start());
        } finally {
          starting = false;
        }
      };
      if (prepare) {
        // The admitted action may write once; browser-start retries never do.
        setPanel(null);
        void prepare().then(start, (cause) => {
          if (controller.signal.aborted) return;
          detach();
          reject(cause);
        });
      } else void start();
    });
  };

  const submitting = panel?.kind === "submitting";
  const needsReview = panel?.kind === "failed" && !panel.retry;
  const terminal = panel?.kind === "result" || needsReview;
  const canHide = panel?.kind === "ready" && panel.launched;
  const target = details
    ? `${details.serviceName} for ${details.agentName}`
    : "your account";
  // Dismissing the dialog cannot undo a code exchange accepted by the server.
  const dialog = (
    <Dialog
      open={panel !== null && !hidden}
      onOpenChange={(open) => {
        if (open || submitting) return;
        if (canHide) setHidden(true);
        else close();
      }}
    >
      {hidden && panel && (
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-border px-4 py-2">
          <p role="status" className="min-w-0 wrap-anywhere text-sm">
            {panel.kind === "result"
              ? `Review access for ${target}.`
              : needsReview
                ? `Connection status needs review: ${target}.`
                : submitting
                  ? `Finishing sign-in: ${target}.`
                  : `Browser sign-in in progress: ${target}. Keep this service open to finish.`}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              ref={resume}
              type="button"
              variant="outline"
              onClick={() => setHidden(false)}
            >
              {panel.kind === "result"
                ? "Review results"
                : needsReview
                  ? "Review sign-in issue"
                  : "Resume sign-in"}
            </Button>
            {!submitting && !terminal && (
              <Button
                ref={cancelSignIn}
                type="button"
                variant="ghost"
                onClick={(event) => {
                  restoreFocus(
                    returnTo.current,
                    heading?.current,
                    event.currentTarget,
                  );
                  close();
                }}
              >
                Cancel sign-in
              </Button>
            )}
          </div>
        </div>
      )}
      <DialogContent
        className="max-h-[90dvh] w-[calc(100%_-_1.5rem)] overflow-y-auto"
        onCloseAutoFocus={(event) => {
          const owner = resume.current ?? returnTo.current;
          if (!owner && !heading) return;
          event.preventDefault();
          if (owner) restoreFocus(owner, heading?.current);
        }}
      >
        <DialogHeader>
          <DialogTitle>
            {panel?.kind === "result"
              ? "Connection results"
              : needsReview
                ? "Review account access"
                : "Connect an account"}
          </DialogTitle>
          <DialogDescription className="wrap-anywhere">
            {panel?.kind === "result"
              ? "Review what was connected and what still needs access."
              : needsReview
                ? `Review connection status for ${target}.`
                : `Sign in to connect ${target}. Return here after signing in with your provider.`}
            {panel?.kind === "ready" &&
              details?.audience &&
              ` ${details.audience}`}
          </DialogDescription>
        </DialogHeader>
        {panel?.kind === "result" ? (
          <div className="grid gap-3 wrap-anywhere text-sm" role="status">
            <p>
              {panel.result.connected.length
                ? `Connected: ${panel.result.connected.join(", ")}.`
                : "No services were connected."}
            </p>
            {panel.result.skipped.length > 0 && (
              <div>
                <p className="font-medium">Not connected</p>
                <ul className="grid gap-1 text-muted-foreground">
                  {panel.result.skipped.map(({ provider, reason }) => (
                    <li key={provider}>
                      {provider}: {reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {panel.result.missing_capabilities.length > 0 && (
              <p className="text-muted-foreground">
                Access not granted:{" "}
                {panel.result.missing_capabilities.join(", ")}.
              </p>
            )}
          </div>
        ) : panel?.kind === "failed" ? (
          <Alert variant="destructive" className="wrap-anywhere">
            <AlertDescription>{panel.message}</AlertDescription>
          </Alert>
        ) : panel?.kind === "starting" || panel?.kind === "submitting" ? (
          <p className="text-sm text-muted-foreground" role="status">
            {panel.kind === "starting"
              ? "Preparing browser sign-in…"
              : "Checking return code…"}
          </p>
        ) : null}
        <form
          className="grid gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (panel?.kind === "ready") panel.submit(draft.trim());
          }}
        >
          {panel?.kind === "ready" && (
            <>
              <Button
                asChild
                variant={panel.launched ? "outline" : "default"}
                size="lg"
                className="w-full justify-self-start sm:w-auto"
              >
                <a
                  href={panel.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  onClick={(event) => {
                    onExternalLink?.(event, panel.href);
                    panel.launch(!event.defaultPrevented);
                  }}
                >
                  Continue in browser
                </a>
              </Button>
              <div className="grid gap-2">
                <Label htmlFor={codeId}>Return code</Label>
                <p
                  id={instructionsId}
                  className="text-sm text-muted-foreground"
                >
                  {panel.automatic
                    ? "If Chat doesn’t finish automatically, paste the return code from the browser here."
                    : "Copy the return code from the browser and paste it here."}{" "}
                  Never paste it into a conversation.
                </p>
                <Input
                  id={codeId}
                  name="receipt"
                  value={draft}
                  onChange={(event) => setDraft(event.currentTarget.value)}
                  aria-describedby={instructionsId}
                  className="h-11 font-mono"
                  autoCapitalize="none"
                  autoComplete="off"
                  spellCheck={false}
                  required
                />
              </div>
            </>
          )}
          <div className="flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
            <Button
              type="button"
              size="lg"
              variant={terminal ? "default" : "outline"}
              disabled={submitting}
              onClick={() => close()}
            >
              {terminal ? "Done" : "Cancel"}
            </Button>
            {canHide && (
              <Button
                type="button"
                size="lg"
                variant="outline"
                onClick={() => setHidden(true)}
              >
                Hide for now
              </Button>
            )}
            {panel?.kind === "ready" && (
              <Button
                type="submit"
                size="lg"
                variant={panel.launched ? "default" : "outline"}
              >
                Submit code
              </Button>
            )}
            {panel?.kind === "failed" && panel.retry && (
              <Button type="button" size="lg" onClick={panel.retry}>
                Try again
              </Button>
            )}
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
  return { connect, dialog };
}
