import { useEffect, useState } from "react";
import { Users, UserRound } from "lucide-react";
import { cn } from "@/lib/utils";
import { useConnectionsHost } from "./connectionsHost";
import { AvatarImage } from "@/components/shared/AvatarImage";
import type { AgentConnections } from "./types";

export function AgentAvatar({
  agent,
  className,
}: {
  agent: Pick<AgentConnections, "agent_name" | "is_shared">;
  className?: string;
}) {
  const Icon = agent.is_shared ? Users : UserRound;
  const { loadAvatar } = useConnectionsHost();
  const path = `/api/connections/agents/${encodeURIComponent(agent.agent_name)}/avatar`;
  const [avatar, setAvatar] = useState<{ path: string; url: string } | null>(
    null,
  );
  useEffect(() => {
    if (!loadAvatar) return;
    const controller = new AbortController();
    let url: string | undefined;
    void loadAvatar(path, controller.signal)
      .then((blob) => {
        if (!blob || controller.signal.aborted) return;
        url = URL.createObjectURL(blob);
        setAvatar({ path, url });
      })
      .catch(() => undefined);
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [loadAvatar, path]);
  const src = loadAvatar
    ? avatar?.path === path
      ? avatar.url
      : undefined
    : path;
  const fallback = <Icon className="h-4 w-4" aria-hidden="true" />;
  const personalTone = !agent.is_shared
    ? "bg-primary/10 text-primary"
    : undefined;
  return src ? (
    <AvatarImage
      src={src}
      fallback={fallback}
      className={cn(personalTone, className)}
    />
  ) : (
    <span
      aria-hidden="true"
      className={cn(
        "flex size-9 shrink-0 items-center justify-center rounded-[28%] border border-border",
        personalTone ?? "bg-secondary text-muted-foreground",
        className,
      )}
    >
      {fallback}
    </span>
  );
}

/**
 * An agent's avatar and name, with whether it is shared beneath the name.
 * `nameId` lets a panel be labelled by the name, and `${nameId}-type` lets
 * the button around it be described by the type.
 */
export function AgentIdentity({
  agent,
  displayName,
  nameId,
}: {
  agent: Pick<AgentConnections, "agent_name" | "is_shared">;
  displayName: string;
  nameId: string;
}) {
  return (
    <>
      <AgentAvatar key={agent.agent_name} agent={agent} />
      <span className="min-w-0">
        <span id={nameId} className="block font-medium">
          {displayName}
        </span>
        <span
          id={`${nameId}-type`}
          className="block text-xs text-muted-foreground"
        >
          {agent.is_shared ? "Shared" : "Personal"}
        </span>
      </span>
    </>
  );
}
