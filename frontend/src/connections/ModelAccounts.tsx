import {
  ModelAccountsPanel,
  personalModelsPath,
  useModelAccounts,
} from "./ModelAccountsPanel";
import { requestConnection, requestDashboard } from "./request";

/** Cookie portal and the separate administrator-only dashboard endpoint. */
export function ModelAccounts({ shared = false }: { shared?: boolean }) {
  const path = shared ? "/api/model-accounts" : personalModelsPath;
  const send = shared ? requestDashboard : requestConnection;
  const state = useModelAccounts(send, path);
  return (
    <ModelAccountsPanel state={state} send={send} path={path} shared={shared} />
  );
}
