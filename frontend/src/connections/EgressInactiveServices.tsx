import { useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "./ConfirmDialog";
import {
  SERVICE_CELL,
  SERVICE_ROW,
  ServiceGroupHeading,
} from "./EgressServiceTable";
import { errorText } from "./request";
import { STACKED } from "./stackedTable";
import { ItemName, StatusLabel } from "./ToolRow";
import type { EgressInactiveReason, EgressInactiveService } from "./types";

const REASON_TEXT: Record<EgressInactiveReason, string> = {
  shadowed:
    "Not in use: your administrator provides a service with this name, and theirs takes precedence.",
  disabled: "This service is off. Its rules and any saved key are kept.",
  invalid: "Not in use: this entry is no longer valid, so it is ignored.",
};

const DELETE_TEXT: Record<EgressInactiveReason, string> = {
  shadowed:
    "This removes your own entry. The administrator's service with this name stays, and so does the key saved for it.",
  disabled: "This deletes the disabled service, its rules and any saved key.",
  invalid: "This removes the invalid entry and any key saved under its name.",
};

function InactiveServiceRow({
  service,
  disabled,
  onEnable,
  onDelete,
}: {
  service: EgressInactiveService;
  disabled: boolean;
  onEnable?: (name: string) => Promise<void>;
  onDelete?: (name: string) => Promise<void>;
}) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState<"enable" | "delete" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async (action: "enable" | "delete") => {
    setConfirming(false);
    setBusy(action);
    setError(null);
    try {
      const change = action === "enable" ? onEnable : onDelete;
      await change?.(service.name);
    } catch (cause) {
      setError(errorText(cause, `Could not ${action} the entry. Try again.`));
    } finally {
      setBusy(null);
    }
  };

  return (
    <tr aria-label={`Inactive service ${service.name}`} className={SERVICE_ROW}>
      <th scope="row" className={SERVICE_CELL.name}>
        <ItemName
          names={[service.name]}
          title={<span className="font-mono text-sm">{service.name}</span>}
        >
          <p className="text-xs text-muted-foreground">
            {REASON_TEXT[service.reason]}
          </p>
        </ItemName>
      </th>
      <td className="px-4 py-3 max-sm:hidden" />
      <td data-label="Status" className={SERVICE_CELL.status}>
        <StatusLabel tone="attention">
          {service.reason === "disabled" ? "Disabled" : "Inactive"}
        </StatusLabel>
      </td>
      <td className={SERVICE_CELL.actions}>
        {onEnable && service.reason === "disabled" && (
          <Button
            size="sm"
            variant="outline"
            className="me-2"
            disabled={busy !== null || disabled}
            aria-label={`Enable service ${service.name}`}
            onClick={() => void run("enable")}
          >
            {busy === "enable" ? "Enabling…" : "Enable service"}
          </Button>
        )}
        {onDelete && (
          <Button
            size="sm"
            variant="outline"
            disabled={busy !== null || disabled}
            aria-label={`Delete inactive service ${service.name}`}
            onClick={() => setConfirming(true)}
          >
            {busy === "delete" ? "Deleting…" : "Delete"}
          </Button>
        )}
        {error && (
          <Alert variant="destructive" className="mt-2 p-2 text-left">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        {onDelete && (
          <ConfirmDialog
            open={confirming}
            title={`Delete inactive ${service.name}?`}
            description={DELETE_TEXT[service.reason]}
            confirmLabel="Delete"
            onCancel={() => setConfirming(false)}
            onConfirm={() => void run("delete")}
          />
        )}
      </td>
    </tr>
  );
}

/**
 * Entries in the agent's own store that the broker ignores, with why, so they
 * do not sit there unseen while still counting toward the caps; a row group
 * of an `EgressServiceTable`.
 */
export function InactiveServices({
  services,
  disabled,
  onEnable,
  onDelete,
}: {
  services: EgressInactiveService[];
  /** Turns actions off while something else is being written. */
  disabled: boolean;
  /** Rejects with an Error whose message the row shows. */
  onEnable?: (name: string) => Promise<void>;
  onDelete?: (name: string) => Promise<void>;
}) {
  if (services.length === 0) return null;
  return (
    <tbody aria-label="Inactive services" className={STACKED.body}>
      <ServiceGroupHeading label="Inactive" />
      {services.map((service) => (
        <InactiveServiceRow
          key={service.name}
          service={service}
          disabled={disabled}
          onEnable={onEnable}
          onDelete={onDelete}
        />
      ))}
    </tbody>
  );
}
