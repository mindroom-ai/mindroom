import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { ConfirmDialog } from "./ConfirmDialog";
import { useConnectionsHost, type AgentDeviceHost } from "./connectionsHost";
import { errorText, HttpStatusError } from "./request";
import { StatusLabel } from "./ToolRow";

type EnabledDevice = { state: "on"; device_id: string; fingerprint: string };
type Device = { allowed: boolean; reason: string | null } & (
  EnabledDevice | { state: "off" | "error" }
);
const action =
  "h-auto min-h-8 max-w-full rounded-lg px-2.5 text-xs whitespace-normal pointer-coarse:min-h-11";
const primary = `${action} bg-primary/12 text-foreground hover:bg-primary/20`;
const secondary = `${action} border border-border bg-card`;
const fallback = "Could not update encrypted rooms. Try again.";
const messages = { unavailableDetail: true };

export function EncryptedRooms({
  agent,
  name,
  host,
}: {
  agent: string;
  name: string;
  host: AgentDeviceHost;
}) {
  const { request } = useConnectionsHost();
  const path = `/api/connections/agents/${encodeURIComponent(agent)}/matrix-device`;
  const scope = useRef<AbortController>(null);
  const [device, setDevice] = useState<Device | null>();
  const [verified, setVerified] = useState<boolean>();
  const [asking, setAsking] = useState<"on" | "off" | null>(null);
  const [older, setOlder] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refresh = useCallback(
    async (signal: AbortSignal) => {
      let status: Device | null | undefined;
      let trusted: boolean | undefined;
      try {
        status = await request<Device>(path, signal, "GET", {}, messages);
        signal.throwIfAborted();
        if (status.allowed && status.state === "on")
          trusted = await host.isVerified(status.device_id, status.fingerprint);
      } catch (cause) {
        const hidden =
          cause instanceof HttpStatusError && [403, 404].includes(cause.status);
        if (status || !hidden) throw cause;
        status = null;
      } finally {
        if (!signal.aborted) {
          setDevice(status);
          setVerified(trusted);
        }
      }
    },
    [host, path, request],
  );
  useEffect(() => {
    const controller = new AbortController();
    scope.current = controller;
    const { signal } = controller;
    setBusy("");
    void refresh(signal).catch((cause: unknown) => {
      if (!signal.aborted) setError(errorText(cause, fallback));
    });
    return () => controller.abort();
  }, [refresh]);

  async function run(step: string, work: (s: AbortSignal) => Promise<void>) {
    const signal = scope.current?.signal;
    if (!signal || signal.aborted) return;
    setAsking(null);
    setBusy(step);
    setError("");
    setNotice("");
    try {
      await work(signal);
    } catch (cause) {
      if (signal.aborted) return;
      setError(errorText(cause, fallback));
      // Keep the action's error even if the status check also fails.
      if (work !== refresh) await refresh(signal).catch(() => undefined);
    } finally {
      if (!signal.aborted) setBusy("");
    }
  }

  async function shareKeys(signal: AbortSignal) {
    setBusy("Adding older messages…");
    const parts = await host.exportRoomKeys();
    for (const part of parts) {
      signal.throwIfAborted();
      await request(`${path}/keys`, signal, "POST", part, messages);
    }
    signal.throwIfAborted();
    const empty = "This device has no keys for older messages.";
    setNotice(parts.length ? "Older messages added." : empty);
  }

  async function verify(device: EnabledDevice, signal: AbortSignal) {
    setBusy("Verifying device…");
    await host.verify(device.device_id, device.fingerprint);
    signal.throwIfAborted();
    setVerified(true);
  }

  function prepare() {
    void run("Checking this session…", async (signal) => {
      const ready = await host.prepare(signal);
      signal.throwIfAborted();
      if (!ready) return;
      if (device?.state === "on") return verify(device, signal);
      setOlder(true);
      setAsking("on");
    });
  }

  function confirm() {
    if (!asking) return;
    const turningOn = asking === "on";
    void run(turningOn ? "Turning on…" : "Turning off…", async (signal) => {
      const method = turningOn ? "POST" : "DELETE";
      const next = await request<Device>(path, signal, method, {}, messages);
      signal.throwIfAborted();
      setDevice(next);
      setVerified(false);
      if (!turningOn) return;
      if (next.state !== "on") throw new Error(next.reason ?? fallback);
      await verify(next, signal);
      if (older) await shareKeys(signal);
    });
  }

  if (device === null || device?.allowed === false) return null;
  if (!device && !error && !busy) return null;
  const state = device?.state;
  const handlers = {
    "Turn on": prepare,
    "Turn off": () => {
      setNotice("");
      setAsking("off");
    },
    "Check again": () => void run("Checking encrypted rooms…", refresh),
    "Add older messages": () => void run("Adding older messages…", shareKeys),
    Verify: prepare,
  };
  let trustText = "";
  if (verified === true) trustText = " Its device is verified.";
  if (verified === false) trustText = " Its device isn’t verified yet.";
  const info = {
    off: {
      label: "Off",
      tone: "unset",
      description: `${name} can’t read or send in your encrypted rooms.`,
      controls: ["Turn on"],
    },
    on: {
      label: "On",
      tone: "set",
      description: `${name} can read your encrypted rooms and send there as you.${trustText}`,
      controls: [verified ? "Add older messages" : "Verify", "Turn off"],
    },
    error: {
      label: "Error",
      tone: "attention",
      description: device?.reason,
      controls: ["Check again", "Turn off"],
    },
  } as const;
  const status = state && info[state];
  const turningOff = asking === "off";
  const controls = status?.controls ?? (["Check again"] as const);
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-border/60 px-4 py-3">
      <div className="min-w-0 grow basis-60 space-y-0.5">
        <div className="flex flex-wrap items-center gap-x-3">
          <h3 className="text-sm font-medium">Encrypted rooms</h3>
          {busy ? (
            <span
              role="status"
              className="flex items-center gap-2 text-sm text-muted-foreground"
            >
              <Loader2 className="size-3.5 animate-spin" aria-hidden="true" />
              {busy}
            </span>
          ) : (
            status && (
              <StatusLabel tone={status.tone}>{status.label}</StatusLabel>
            )
          )}
        </div>
        {status?.description && status.description !== error && (
          <p className="text-xs text-muted-foreground">{status.description}</p>
        )}
        {(error || notice) && (
          <p
            role={error ? "alert" : "status"}
            className={
              error
                ? "text-xs text-destructive"
                : "text-xs text-muted-foreground"
            }
          >
            {error || notice}
          </p>
        )}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {controls.map((label) => (
          <Button
            key={label}
            size="sm"
            disabled={!!busy}
            variant={state === "off" ? "secondary" : "ghost"}
            className={state === "off" ? primary : secondary}
            onClick={() => handlers[label]()}
          >
            {label}
          </Button>
        ))}
      </div>
      <ConfirmDialog
        open={asking !== null}
        destructive={turningOff}
        title={
          turningOff
            ? `Turn off encrypted rooms for ${name}?`
            : `Let ${name} use your encrypted rooms?`
        }
        description={
          turningOff
            ? `This removes ${name}’s device and its keys. What it already read stays in its conversations.`
            : `${name} gets its own device on your account. It can read every encrypted room you are in, and send there as you. Other people see its messages as yours.`
        }
        confirmLabel={turningOff ? "Turn off" : "Turn on"}
        onCancel={() => setAsking(null)}
        onConfirm={confirm}
      >
        {asking === "on" && (
          <>
            <label className="flex items-start gap-3 rounded-lg border border-border p-3 text-sm">
              <Checkbox
                className="mt-0.5"
                aria-label="Also read older messages"
                checked={older}
                onCheckedChange={(v) => setOlder(v === true)}
              />
              <span className="space-y-0.5">
                <span className="block font-medium">
                  Also read older messages
                </span>
                <span className="block text-xs text-muted-foreground">
                  Gives {name} the room keys this device has.
                </span>
              </span>
            </label>
            <p className="text-xs text-muted-foreground">
              {name} doesn’t ask before it reads. Text in a message or web page
              could trick it into reading a room and repeating it somewhere
              else.
            </p>
          </>
        )}
      </ConfirmDialog>
    </div>
  );
}
