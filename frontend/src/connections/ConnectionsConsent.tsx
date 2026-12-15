import {
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent,
} from "react";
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
import type { connectWithPopup } from "./oauthPopup";
import { errorText, type requestConnection } from "./request";

interface Completion {
  connected: string[];
  skipped: { provider: string; reason: string }[];
  missing_capabilities: string[];
}

type Panel =
  | { kind: "starting" | "submitting" }
  | { kind: "ready"; href: string; submit: (receipt: string) => void }
  | { kind: "failed"; message: string; retry: () => void }
  | { kind: "result"; result: Completion };

type ExternalLink = (event: MouseEvent<HTMLAnchorElement>, url: string) => void;

const CANCELLED = "Authorization was cancelled.";
const START_FAILED = "Could not start the connection. Try again.";
const COMPLETE_FAILED = "Could not finish the connection. Try again.";
const isTextList = (values: unknown) =>
  Array.isArray(values) && values.every((value) => typeof value === "string");

function browserUrl(value: unknown): URL | null {
  if (typeof value !== "string") return null;
  try {
    const url = new URL(value);
    if (url.username || url.password) return null;
    if (url.protocol === "https:") return url;
    const host = url.hostname.replace(/\.$/, "");
    // Allow plain HTTP only for local development, never a remote sign-in.
    if (
      url.protocol === "http:" &&
      (host === "localhost" ||
        host.endsWith(".localhost") ||
        host === "[::1]" ||
        /^127(?:\.\d+){3}$/.test(host))
    )
      return url;
  } catch {
    // An invalid URL is not an actionable browser link.
  }
  return null;
}

/** A deliberate browser handoff for Chat; standalone keeps the existing popup. */
export function useConnectionsConsent(
  request: typeof requestConnection,
  onExternalLink?: ExternalLink,
) {
  const [panel, setPanel] = useState<Panel | null>(null);
  const cancelActive = useRef<(() => void) | null>(null);
  const codeId = useId();
  const instructionsId = `${codeId}-instructions`;

  useLayoutEffect(() => {
    // Hosts key the workspace by scope; also discard drafts if its request changes in place.
    setPanel(null);
    return () => cancelActive.current?.();
  }, [request]);

  const close = () => {
    cancelActive.current?.();
    setPanel(null);
  };

  const connect: typeof connectWithPopup = async (
    provider,
    authorize,
    signal,
  ) => {
    if (signal.aborted) throw new Error(CANCELLED);
    cancelActive.current?.();
    return new Promise<void>((resolve, reject) => {
      const controller = new AbortController();
      let starting = false;
      const detach = () => {
        signal.removeEventListener("abort", close);
        cancelActive.current = null;
      };
      cancelActive.current = () => {
        detach();
        controller.abort();
        reject(new Error(CANCELLED));
      };
      signal.addEventListener("abort", close, { once: true });

      const retry = () => void start();
      const fail = (cause: unknown, fallback: string) => {
        if (!controller.signal.aborted)
          setPanel({
            kind: "failed",
            message: errorText(cause, fallback),
            retry,
          });
      };
      const start = async () => {
        if (controller.signal.aborted || starting) return;
        starting = true;
        setPanel({ kind: "starting" });
        try {
          // The caller owns the start request. A local cancel still discards its answer.
          const data = await authorize();
          if (controller.signal.aborted) return;
          if (!data) throw new Error(START_FAILED);
          const href = browserUrl(data.auth_url)?.href;
          const completion = browserUrl(data.completion_origin);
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
            completion.href !== `${completion.origin}/` ||
            href.includes(completion_secret)
          )
            throw new Error(START_FAILED);

          let submitted = false;
          const submit = async (receipt: string) => {
            if (!receipt || submitted || controller.signal.aborted) return;
            submitted = true;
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
                    "This return code is invalid or has expired. Start again in the browser.",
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
              // Refresh the caller even if a partial result stays visible after its row goes away.
              detach();
              setPanel(showDetails ? { kind: "result", result } : null);
              resolve();
            } catch (cause) {
              fail(cause, COMPLETE_FAILED);
            }
          };
          setPanel({ kind: "ready", href, submit });
        } catch (cause) {
          fail(cause, START_FAILED);
        } finally {
          starting = false;
        }
      };
      retry();
    });
  };

  const dialog = (
    <Dialog open={panel !== null} onOpenChange={(open) => !open && close()}>
      <DialogContent className="max-h-[90dvh] w-[calc(100%_-_1.5rem)] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>
            {panel?.kind === "result"
              ? "Connection results"
              : "Connect an account"}
          </DialogTitle>
          <DialogDescription>
            {panel?.kind === "result"
              ? "Review what was connected and what still needs access."
              : "Sign in with your provider in the browser, then return here to finish."}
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
            if (panel?.kind !== "ready") return;
            const receipt = new FormData(event.currentTarget).get("receipt");
            if (typeof receipt === "string") panel.submit(receipt.trim());
          }}
        >
          {panel?.kind === "ready" && (
            <>
              <Button
                asChild
                variant="outline"
                size="lg"
                className="w-full justify-self-start sm:w-auto"
              >
                <a
                  href={panel.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  onClick={(event) => onExternalLink?.(event, panel.href)}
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
                  Copy your own return code from the browser and paste it into
                  this dialog only. Never paste it into a conversation.
                </p>
                <Input
                  id={codeId}
                  name="receipt"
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
              variant={panel?.kind === "result" ? "default" : "outline"}
              onClick={close}
            >
              {panel?.kind === "result" ? "Done" : "Cancel"}
            </Button>
            {panel?.kind === "ready" && (
              <Button type="submit" size="lg">
                Submit code
              </Button>
            )}
            {panel?.kind === "failed" && (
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
