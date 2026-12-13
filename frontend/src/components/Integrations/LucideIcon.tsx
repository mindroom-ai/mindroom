import * as lucide from "lucide-react";
import { createElement, type ComponentType, type ReactNode } from "react";

function normalizeIconName(name: string): string {
  return name
    .replace(/^Lucide/, "")
    .replace(/Icon$/, "")
    .replace(/-/g, "")
    .toLowerCase();
}

// This module is already lazy-loaded. Named exports include aliases; the icons
// catalog identifies the actual glyphs, excluding helpers like the base Icon.
const glyphs: ReadonlySet<unknown> = new Set(Object.values(lucide.icons));
const lucideIcons = new Map<string, ComponentType<{ className?: string }>>();
for (const [name, icon] of Object.entries(lucide)) {
  if (glyphs.has(icon)) {
    lucideIcons.set(normalizeIconName(name), icon as lucide.LucideIcon);
  }
}

export default function LucideIcon({
  name,
  className,
  fallback,
}: {
  name: string;
  className: string;
  fallback: ReactNode;
}) {
  const Icon = lucideIcons.get(normalizeIconName(name));
  return Icon ? createElement(Icon, { className }) : fallback;
}
