import { useCallback, useEffect, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useConnectionsHost, useConnectionsRefresh } from "./connectionsHost";
import { EgressAgentRow } from "./EgressAgentRow";
import { loadPresets } from "./EgressAgentSection";
import { errorText } from "./request";
import { STACKED } from "./stackedTable";
import type {
  EgressCredentialAgent,
  EgressCredentialList,
  EgressPresetCatalog,
} from "./types";

/** Personal page to connect accounts or set the API keys the egress broker injects for each agent. */
export function EgressCredentialsPanel({ agentName }: { agentName?: string }) {
  const { request: requestConnection, embedded } = useConnectionsHost();
  const region = useRef<HTMLDivElement>(null);
  const [agents, setAgents] = useState<EgressCredentialAgent[] | null>(null);
  const [catalog, setCatalog] = useState<EgressPresetCatalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<ReadonlySet<string>>(
    () => new Set(agentName ? [agentName] : []),
  );
  const request = useRef<AbortController | null>(null);
  const loaded = agents !== null;

  const load = useCallback(async () => {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    try {
      const data = await requestConnection<EgressCredentialList>(
        "/api/connections/egress",
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setAgents(data.agents);
      setError(null);
    } catch (cause) {
      if (!controller.signal.aborted)
        setError(
          errorText(
            cause,
            "Could not load your API keys. Reload this page to try again.",
          ),
        );
    }
  }, [requestConnection]);

  useEffect(() => {
    void load();
    return () => request.current?.abort();
  }, [load]);
  useConnectionsRefresh(load);

  // Without the presets the rows only leave out Add another account.
  useEffect(() => {
    const controller = new AbortController();
    void loadPresets(requestConnection, controller.signal).then(
      (next) => {
        if (!controller.signal.aborted) setCatalog(next);
      },
      () => {},
    );
    return () => controller.abort();
  }, [requestConnection]);

  // The linked agent's row exists only once the listing is in, after the browser looked for it.
  useEffect(() => {
    if (loaded && agentName) {
      const id = `egress-agent-${agentName}`;
      const heading = Array.from(
        region.current?.querySelectorAll("span[id]") ?? [],
      ).find((item) => item.id === id);
      heading?.scrollIntoView({ block: "nearest" });
    }
  }, [agentName, loaded]);

  const toggle = (agentName: string) =>
    setOpen((current) => {
      const next = new Set(current);
      if (!next.delete(agentName)) next.add(agentName);
      return next;
    });

  return (
    <div ref={region} className="space-y-6">
      {embedded && (
        <details className="rounded-2xl border bg-card px-4 py-3 text-sm">
          <summary className="cursor-pointer font-medium">
            How Agent Keys works
          </summary>
          <p className="mt-2 text-muted-foreground">
            MindRoom adds saved keys to matching requests; agents cannot read
            them back. A website can return a key in its response, so only add
            keys for sites you trust.
          </p>
        </details>
      )}
      {error && (
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
          <Button
            variant="outline"
            size="sm"
            className="mt-3"
            onClick={() => void load()}
          >
            Retry Agent Keys
          </Button>
        </Alert>
      )}
      {!agents && !error && <p role="status">Loading your API keys…</p>}
      {embedded &&
        agents &&
        agentName &&
        !agents.some((agent) => agent.agent_name === agentName) && (
          <Alert>
            <AlertDescription>
              This agent is not available on this server.
            </AlertDescription>
          </Alert>
        )}
      {agents?.length === 0 && (
        <p className="text-sm text-muted-foreground">
          None of the agents available to you use Agent Keys.
        </p>
      )}
      {agents && agents.length > 0 && (
        <div className="overflow-hidden rounded-2xl border bg-card shadow-sm">
          <div className="flex items-center gap-2 border-b px-5 py-4">
            <h2 className="font-semibold">Agents</h2>
            <span className="rounded-md bg-muted px-2 py-0.5 text-xs text-muted-foreground">
              {agents.length}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table
              aria-label="Agents"
              className={`w-full text-sm sm:min-w-[680px] ${STACKED.table}`}
            >
              <thead
                className={`bg-muted/30 text-left text-xs text-muted-foreground ${STACKED.head}`}
              >
                <tr>
                  {["Agent", "Keys and accounts"].map((column) => (
                    <th
                      key={column}
                      scope="col"
                      className="px-5 py-3 font-medium"
                    >
                      {column}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className={STACKED.body}>
                {agents.map((agent) => (
                  <EgressAgentRow
                    key={agent.agent_name}
                    agent={agent}
                    catalog={catalog}
                    open={open.has(agent.agent_name)}
                    onToggle={() => toggle(agent.agent_name)}
                    onChanged={() => {
                      if (!request.current?.signal.aborted) void load();
                    }}
                  />
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
