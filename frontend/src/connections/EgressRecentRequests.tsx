import { useEffect, useRef, useState } from "react";
import { ChevronDown, RefreshCw } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { PASSED_THROUGH, passThroughCaption } from "./accountCopy";
import { breakAfterUnderscores } from "./breakAfterUnderscores";
import { useConnectionsHost } from "./connectionsHost";
import { errorText } from "./request";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import type { EgressLogRecord } from "./types";

const LOG_LIMIT = 50;
/** How many of the newest requests the table shows before Show all. */
const LOG_PREVIEW = 10;

type LogState =
  | { kind: "loading" }
  | { kind: "ready"; records: EgressLogRecord[] }
  | { kind: "error"; message: string };

/**
 * Recent brokered requests for one agent, loaded when the table is opened: the
 * caller's own, or with `everyone` (a shared or unscoped agent the caller
 * manages) every requester's, with a User column. `shared` marks a shared or
 * unscoped agent, whose credential managers can see the requests too.
 */
export function EgressRecentRequests({
  agentName,
  shared,
  everyone,
}: {
  agentName: string;
  shared: boolean;
  everyone: boolean;
}) {
  const { request: requestConnection } = useConnectionsHost();
  const [open, setOpen] = useState(false);
  const [log, setLog] = useState<LogState>({ kind: "loading" });
  const [showAll, setShowAll] = useState(false);
  const request = useRef<AbortController | null>(null);

  async function load() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setLog({ kind: "loading" });
    try {
      const data = await requestConnection<{ records: EgressLogRecord[] }>(
        `/api/connections/egress/logs?agent_name=${encodeURIComponent(agentName)}&limit=${LOG_LIMIT}`,
        controller.signal,
      );
      if (!controller.signal.aborted)
        setLog({ kind: "ready", records: data.records });
    } catch (cause) {
      if (!controller.signal.aborted)
        setLog({
          kind: "error",
          message: errorText(
            cause,
            "Could not load your recent requests. Try again.",
          ),
        });
    }
  }

  useEffect(() => () => request.current?.abort(), []);

  const toggle = () => {
    if (!open) void load();
    setOpen(!open);
  };

  // The newest come first, so the first few are the ones to look at.
  const records = log.kind === "ready" ? log.records : [];
  const shownRecords = showAll ? records : records.slice(0, LOG_PREVIEW);

  return (
    <div className="border-t border-border/60">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={open ? `egress-log-${agentName}` : undefined}
        onClick={toggle}
        className="flex w-full items-center justify-between gap-3 px-5 py-3 text-left text-sm font-medium hover:bg-foreground/[0.035] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      >
        Recent requests
        <ChevronDown
          aria-hidden="true"
          className={`h-4 w-4 text-muted-foreground transition-transform motion-reduce:transition-none ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && (
        <div id={`egress-log-${agentName}`} className="space-y-2 px-5 pb-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-muted-foreground">
              {everyone
                ? `The last ${LOG_LIMIT} requests through this agent's sandbox, from everyone who uses it, newest first.`
                : `Your last ${LOG_LIMIT} requests through this agent's sandbox, newest first.`}{" "}
              Only the method, host, and path are kept, never what was sent.
            </p>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={log.kind === "loading"}
              onClick={() => void load()}
            >
              <RefreshCw className="mr-2 h-3.5 w-3.5" aria-hidden="true" />
              Refresh
            </Button>
          </div>
          {log.kind === "loading" && (
            <p role="status" className="text-sm text-muted-foreground">
              Loading recent requests…
            </p>
          )}
          {log.kind === "error" && (
            <Alert variant="destructive" className="p-2">
              <AlertDescription>{log.message}</AlertDescription>
            </Alert>
          )}
          {log.kind === "ready" && records.length === 0 && (
            <p className="text-sm text-muted-foreground">
              No requests logged yet.
            </p>
          )}
          {records.length > 0 && (
            <div className="overflow-x-auto rounded-md border border-border/60">
              <table
                aria-label={`Recent requests for ${agentName}`}
                className={`w-full text-left text-sm ${STACKED.table}`}
              >
                <caption className="px-3 py-2 text-left text-xs text-muted-foreground max-sm:block">
                  {passThroughCaption(shared, everyone)}
                </caption>
                <thead
                  className={`bg-muted/40 text-xs text-muted-foreground ${STACKED.head}`}
                >
                  <tr>
                    {[
                      "Time",
                      ...(everyone ? ["User"] : []),
                      "Method",
                      "Host",
                      "Path",
                      "Service",
                      "Status",
                    ].map((column) => (
                      <th key={column} className="px-3 py-2 font-medium">
                        {column}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className={STACKED.body}>
                  {shownRecords.map((record, index) => {
                    const refusal =
                      record.code ??
                      (record.kind === "denied" ? "refused" : null);
                    // A tunnel the broker only relayed carries no key; a refused one never opened.
                    const passedThrough =
                      record.method === "CONNECT" &&
                      record.service === null &&
                      refusal === null;
                    const cell = `px-3 py-2 ${STACKED_CELL} ${STACKED_LABEL} max-sm:py-1`;
                    return (
                      <tr
                        // The log has no unique ids and can repeat identical requests.
                        key={`${record.at}-${index}`}
                        className={`border-t border-border/60 ${STACKED.row} max-sm:py-2`}
                      >
                        <td
                          data-label="Time"
                          className={`whitespace-nowrap ${cell}`}
                        >
                          {new Date(record.at).toLocaleString()}
                        </td>
                        {everyone && (
                          <td data-label="User" className={`break-all ${cell}`}>
                            {record.requester_id ?? "-"}
                          </td>
                        )}
                        <td
                          data-label="Method"
                          className={`font-mono text-xs ${cell}`}
                        >
                          {record.method}
                        </td>
                        <td data-label="Host" className={cell}>
                          {record.host}
                        </td>
                        <td
                          data-label="Path"
                          className={`font-mono text-xs sm:max-w-[14rem] sm:truncate ${cell}`}
                          title={record.path}
                        >
                          {record.path || "-"}
                        </td>
                        <td data-label="Service" className={cell}>
                          {passedThrough
                            ? PASSED_THROUGH
                            : (record.service ?? "-")}
                        </td>
                        <td data-label="Status" className={cell}>
                          <Badge
                            variant={
                              record.status >= 400 ? "destructive" : "secondary"
                            }
                            className="font-normal"
                          >
                            {record.status}
                          </Badge>
                          {refusal && (
                            <div className="mt-1 text-xs text-muted-foreground">
                              {breakAfterUnderscores(refusal)}
                            </div>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          {records.length > LOG_PREVIEW && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => setShowAll(!showAll)}
            >
              {showAll
                ? `Show latest ${LOG_PREVIEW}`
                : `Show all (${records.length})`}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}
