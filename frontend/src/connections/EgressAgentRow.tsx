import { useLayoutEffect, useRef } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import { AgentIdentity } from "./AgentAvatar";
import { EgressSignInScopeContext } from "./connectionsHost";
import { EgressAgentSection } from "./EgressAgentSection";
import { keysSetText } from "./egressRowText";
import { STACKED, STACKED_CELL, STACKED_LABEL } from "./stackedTable";
import type { EgressCredentialAgent, EgressPresetCatalog } from "./types";

/** One agent's row, with its services below it while it is open. */
export function EgressAgentRow({
  agent,
  catalog,
  open,
  onToggle,
  onChanged,
}: {
  agent: EgressCredentialAgent;
  catalog: EgressPresetCatalog | null;
  open: boolean;
  onToggle: () => void;
  onChanged: () => void;
}) {
  const signInScope = useRef<AbortController | null>(null);
  useLayoutEffect(() => {
    if (!open) return;
    const scope = new AbortController();
    signInScope.current = scope;
    return () => scope.abort();
  }, [open]);

  return (
    <>
      <tr
        className={`border-t transition-colors hover:bg-muted/30 ${STACKED.row} max-sm:px-0 max-sm:py-2 ${open ? "bg-muted/30" : ""}`}
      >
        <td className={`px-5 py-4 ${STACKED_CELL} max-sm:px-4 max-sm:py-1.5`}>
          <button
            type="button"
            className="flex w-full items-center gap-3 rounded-md text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            aria-label={`${open ? "Collapse" : "Expand"} ${agent.agent_display_name}`}
            aria-describedby={`egress-agent-${agent.agent_name}-type`}
            aria-expanded={open}
            aria-controls={`egress-agent-panel-${agent.agent_name}`}
            onClick={onToggle}
          >
            {open ? (
              <ChevronDown
                className="h-4 w-4 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            ) : (
              <ChevronRight
                className="h-4 w-4 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            )}
            <AgentIdentity
              agent={{ agent_name: agent.agent_name, is_shared: agent.shared }}
              displayName={agent.agent_display_name}
              nameId={`egress-agent-${agent.agent_name}`}
            />
          </button>
        </td>
        <td
          data-label="Keys and accounts"
          className={`px-5 py-4 text-muted-foreground tabular-nums ${STACKED_CELL} ${STACKED_LABEL} max-sm:px-4 max-sm:py-1.5`}
        >
          {keysSetText(agent.services)}
        </td>
      </tr>
      {/* Hidden rather than removed, so closing the row keeps an open editor
          and lets a write under way finish. */}
      <tr className={STACKED.row} hidden={!open}>
        <td
          colSpan={2}
          className={`border-t border-border/60 p-0 ${STACKED_CELL}`}
        >
          <EgressSignInScopeContext
            value={() => signInScope.current?.signal ?? AbortSignal.abort()}
          >
            <EgressAgentSection
              agent={agent}
              catalog={catalog}
              onChanged={onChanged}
            />
          </EgressSignInScopeContext>
        </td>
      </tr>
    </>
  );
}
