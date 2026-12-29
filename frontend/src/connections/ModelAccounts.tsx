import { ModelAccountsPanel, useModelAccounts } from "./ModelAccountsPanel";
import { requestDashboard } from "./request";

/** The dashboard's shared Codex connections use its administrator-only endpoint. */
export function ModelAccounts() {
  const state = useModelAccounts(requestDashboard, "/api/model-accounts");
  return <ModelAccountsPanel state={state} shared />;
}
