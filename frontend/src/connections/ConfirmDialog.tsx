import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

/**
 * A question with a Cancel and one answer, destructive unless told otherwise,
 * for the actions a row confirms; `children` go between the question and the
 * answers, such as a choice the answer takes.
 */
export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel,
  destructive = true,
  cancelLabel = "Cancel",
  closeLabel,
  onCancel,
  onConfirm,
  children,
}: {
  open: boolean;
  title: ReactNode;
  description: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  closeLabel?: string;
  destructive?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
  children?: ReactNode;
}) {
  const action = "h-auto min-h-11 min-w-0 whitespace-normal";
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onCancel()}>
      {/* A long choice scrolls, so the answers stay reachable on a short screen. */}
      <DialogContent
        closeLabel={closeLabel}
        className="max-h-[90dvh] w-[calc(100%-2rem)] grid-cols-1 overflow-y-auto wrap-anywhere"
      >
        <DialogHeader className="text-start sm:text-start">
          <DialogTitle className="leading-snug">{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        {children}
        <DialogFooter className="gap-2 sm:flex-wrap sm:space-x-0">
          <Button variant="outline" className={action} onClick={onCancel}>
            {cancelLabel}
          </Button>
          <Button
            variant={destructive ? "destructive" : "default"}
            className={
              destructive
                ? action
                : `${action} rounded-xl bg-primary text-primary-foreground hover:bg-primary hover:underline`
            }
            onClick={onConfirm}
          >
            {confirmLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
