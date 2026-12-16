import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { AgentTable } from "./AgentTable";
import { useConnectionsHost, useConnectionsRefresh } from "./connectionsHost";
import { errorText } from "./request";
import type { McpSelectionState } from "./useMcpSelection";
import type {
  AgentConnections,
  AgentState,
  ConnectionList,
  ConnectionService,
  ConnectionStatus,
} from "./types";

/** How many agents' states load at once. */
const STATE_REQUESTS = 6;

/** An agent's last loaded state, `null` while none could be loaded, stamped when its request started. */
interface LoadedState {
  state: AgentState | null;
  requestedAt: number;
}

/** Whether a card's own status found its account connected, stamped when it arrived. */
interface CardStatus {
  connected: boolean;
  attention: boolean;
  at: number;
  refreshVersion: number;
}

const accountKey = (agent: string, provider: string) =>
  JSON.stringify([agent, provider]);

/**
 * Load every agent's state after the catalog, a few at a time, and merge each
 * into its agent as it arrives. An account change reloads them all; an agent
 * keeps its last state until a new one loads, and one that never loaded is
 * unknown. A status a card loads after its agent's state was requested wins
 * over that state, so the newest answer counts.
 */
function useAgentStates(
  catalog: ConnectionList | null,
  refreshVersion: number,
) {
  const { request: requestConnection } = useConnectionsHost();
  const [states, setStates] = useState<Record<string, LoadedState>>({});
  const [cards, setCards] = useState<Record<string, CardStatus>>({});
  const clock = useRef(0);
  useEffect(() => {
    if (!catalog) return;
    const controller = new AbortController();
    const queue = catalog.agents.map((agent) => agent.agent_name);
    const loadNext = async (): Promise<void> => {
      const name = queue.shift();
      if (name === undefined || controller.signal.aborted) return;
      const requestedAt = (clock.current += 1);
      const state = await requestConnection<AgentState>(
        `/api/connections/agents/${encodeURIComponent(name)}/state`,
        controller.signal,
      ).catch(() => null);
      if (!controller.signal.aborted)
        setStates((known) =>
          state === null && known[name]
            ? known
            : { ...known, [name]: { state, requestedAt } },
        );
      return loadNext();
    };
    for (let started = 0; started < STATE_REQUESTS; started += 1)
      void loadNext();
    return () => controller.abort();
  }, [catalog, refreshVersion, requestConnection]);
  const onAccountStatus = useCallback(
    (agentName: string, provider: string, status: ConnectionStatus | null) => {
      const key = accountKey(agentName, provider);
      if (!status) {
        setCards((known) => {
          const previous = known[key];
          return previous?.attention
            ? { ...known, [key]: { ...previous, attention: false } }
            : known;
        });
        return;
      }
      const card = {
        connected: status.connected,
        attention: status.reset_required || Boolean(status.issue),
        at: (clock.current += 1),
        refreshVersion,
      };
      setCards((known) => ({ ...known, [key]: card }));
    },
    [refreshVersion],
  );
  const agents = useMemo(
    () =>
      catalog?.agents.map((agent) => {
        const loaded = states[agent.agent_name];
        if (!loaded) return agent;
        const { state, requestedAt } = loaded;
        if (!state) return { ...agent, state_unavailable: true };
        return {
          ...agent,
          services: agent.services.map((service) => {
            const card = cards[accountKey(agent.agent_name, service.provider)];
            return {
              ...service,
              connected:
                card && card.at > requestedAt
                  ? card.connected
                  : (state.connected[service.provider] ?? false),
            };
          }),
          consent_groups: state.consent_groups,
          egress_services: state.egress_services,
        };
      }) ?? null,
    [catalog, states, cards],
  );
  const hasIssue = (agent: AgentConnections, service: ConnectionService) => {
    const card = cards[accountKey(agent.agent_name, service.provider)];
    return (
      service.can_manage &&
      card?.refreshVersion === refreshVersion &&
      card.attention
    );
  };
  return { agents, onAccountStatus, hasIssue };
}

export function useAgentCatalog(enabled = true) {
  const { request } = useConnectionsHost();
  const [connections, setConnections] = useState<ConnectionList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const retry = () => {
    setError(null);
    setVersion((value) => value + 1);
  };
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    void request<ConnectionList>("/api/connections", controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) {
          setError(null);
          setConnections(data);
        }
      },
      (cause) => {
        if (!controller.signal.aborted)
          setError(errorText(cause, "Could not load connections."));
      },
    );
    return () => controller.abort();
  }, [enabled, request, version]);
  return { connections, error, retry };
}

export function AgentsPanel({
  catalog,
  mcp,
  agentName,
  preferenceScope,
}: {
  catalog: ReturnType<typeof useAgentCatalog>;
  mcp: McpSelectionState;
  agentName?: string;
  preferenceScope?: string;
}) {
  const [refreshVersion, setRefreshVersion] = useState(0);
  const refresh = useCallback(
    () => setRefreshVersion((value) => value + 1),
    [],
  );
  useConnectionsRefresh(refresh);
  const { agents, onAccountStatus, hasIssue } = useAgentStates(
    catalog.connections,
    refreshVersion,
  );
  return (
    <>
      <AgentCatalogFeedback catalog={catalog} />
      {agentName &&
        agents &&
        !agents.some((agent) => agent.agent_name === agentName) && (
          <Alert>
            <AlertDescription>
              This agent is not available on this server.
            </AlertDescription>
          </Alert>
        )}
      {agents && (
        <AgentTable
          key={JSON.stringify([preferenceScope, agentName])}
          agentName={agentName}
          preferenceScope={preferenceScope}
          hasIssue={hasIssue}
          agents={agents}
          mcp={mcp}
          refreshVersion={refreshVersion}
          onConnectionChange={refresh}
          onAccountStatus={onAccountStatus}
        />
      )}
    </>
  );
}

export function AgentCatalogFeedback({
  catalog,
}: {
  catalog: ReturnType<typeof useAgentCatalog>;
}) {
  if (catalog.error)
    return (
      <Alert variant="destructive">
        <AlertDescription>{catalog.error}</AlertDescription>
        <Button
          variant="outline"
          size="sm"
          className="mt-3"
          onClick={catalog.retry}
        >
          Retry agents
        </Button>
      </Alert>
    );
  return !catalog.connections && <p role="status">Loading your connections…</p>;
}
