import { createElement } from "react";
import { cn } from "@/lib/utils";
import {
  AlarmClockCheck,
  Book,
  CalendarDays,
  Database,
  FileText,
  FolderOpen,
  Mail,
  MapPin,
  MessageSquare,
  Plug,
  Sparkles,
  Terminal,
} from "lucide-react";

// Category icons, not company logos. A fixed registry keeps provider metadata
// from pulling the dashboard's generated catalog into the consumer build.
const icons = new Map([
  ["alarmclockcheck", AlarmClockCheck],
  ["alarmcheck", AlarmClockCheck],
  ["book", Book],
  ["calendar", CalendarDays],
  ["database", Database],
  ["drive", FolderOpen],
  ["docs", FileText],
  ["mail", Mail],
  ["map", MapPin],
  ["chat", MessageSquare],
  ["openai", Sparkles],
  ["terminal", Terminal],
]);

const compact = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, "");

function serviceGlyph(names: string[], iconName?: string | null) {
  const configured = (iconName ?? "").replace(
    /^(Lucide|Fa|Fi|Si|Gi|Tb|Vsc|Wi|Aws)(?=[A-Z])/,
    "",
  );
  const explicit = compact(configured).replace(/icon$/, "");
  const searchable = [explicit, ...names.map(compact)];
  const icon =
    icons.get(explicit) ??
    [...icons].find(([key]) =>
      searchable.some((name) => name.includes(key)),
    )?.[1] ??
    Plug;
  return createElement(icon);
}

export function ConnectionIcon({
  names,
  iconName,
  className,
}: {
  names: string[];
  iconName?: string | null;
  className?: string;
}) {
  return (
    <span
      aria-hidden="true"
      className={cn(
        "flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-muted/60 text-primary ring-1 ring-inset ring-border/60",
        className,
      )}
    >
      {serviceGlyph(names, iconName)}
    </span>
  );
}
