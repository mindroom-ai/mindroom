import {
  createContext,
  useContext,
  type ComponentType,
  type ReactNode,
} from "react";

// undefined retains the standalone Radix behavior; null waits for the embed container.
export const PortalContainerContext = createContext<
  HTMLElement | null | undefined
>(undefined);

type PortalProps = {
  children?: ReactNode;
  container?: Element | DocumentFragment | null;
  forceMount?: true;
};

export function scopedPortal(Portal: ComponentType<PortalProps>) {
  return function ScopedPortal({ container, ...props }: PortalProps) {
    const scope = useContext(PortalContainerContext);
    if (scope === null) return null;
    return <Portal {...props} container={scope ?? container} />;
  };
}
