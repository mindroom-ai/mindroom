import { TAB_OWNERSHIP_STORAGE_KEY, INSTANCE_ID_STORAGE_KEY, RELOAD_HANDOFF_STORAGE_KEY, storedReloadState } from "./reload_handoff.js";

const els = {
  pill: document.getElementById("status-pill"),
  browser: document.getElementById("browser-label"),
  version: document.getElementById("version-label"),
  error: document.getElementById("error-banner"),
  update: document.getElementById("update-banner"),
  updateText: document.getElementById("update-text"),
  reloadBtn: document.getElementById("reload-btn"),
  recovery: document.getElementById("recovery-banner"),
  recoverBtn: document.getElementById("recover-btn"),
  actions: document.getElementById("actions"),
  tabs: document.getElementById("tabs-section"),
  attachBtn: document.getElementById("attach-btn"),
  pauseBtn: document.getElementById("pause-btn"),
  activateBtn: document.getElementById("activate-btn"),
  count: document.getElementById("attached-count"),
  closeAgentTabsBtn: document.getElementById("close-agent-tabs-btn"),
  detachAllBtn: document.getElementById("detach-all-btn"),
  list: document.getElementById("attached-list"),
  empty: document.getElementById("empty-tabs"),
};

const manifestVersion = chrome.runtime.getManifest?.().version;
els.version.textContent = manifestVersion ? `v${manifestVersion}` : "";
let workerMissing = false;

function showError(message) {
  if (!message) {
    els.error.textContent = "";
    els.error.classList.add("hidden");
    return;
  }
  els.error.textContent = message;
  els.error.classList.remove("hidden");
}

function showWorkerMissing() {
  if (workerMissing) return;
  workerMissing = true;
  showError("");
  els.pill.className = "pill pill-offline";
  els.pill.textContent = "Not responding";
  els.actions.classList.add("hidden");
  els.tabs.classList.add("hidden");
  renderReload(null);
  els.recovery.classList.remove("hidden");
  void chrome.action.setBadgeText({ text: "" }).catch(() => {});
}

async function requestStatus(action, extra = {}) {
  let response;
  try {
    response = await chrome.runtime.sendMessage({ action, ...extra });
  } catch (err) {
    if (err?.message !== "Could not establish connection. Receiving end does not exist.") throw err;
    showWorkerMissing();
    return null;
  }
  if (!response?.ok) throw new Error(response?.error || "Action failed.");
  return response.status;
}

async function sendAction(action, extra) {
  if (action !== "getStatus") showError("");
  try {
    const status = await requestStatus(action, extra);
    if (status) render(status);
  } catch (err) {
    showError(err?.message || String(err));
  }
}

async function reloadWithoutWorker() {
  try {
    const [session, local] = await Promise.all([
      chrome.storage.session.get([TAB_OWNERSHIP_STORAGE_KEY, INSTANCE_ID_STORAGE_KEY]),
      chrome.storage.local.get(RELOAD_HANDOFF_STORAGE_KEY),
    ]);
    const { ownership, instanceId } = storedReloadState(session, local[RELOAD_HANDOFF_STORAGE_KEY]);
    // Pause already lives in local storage. Carry only the state that a reload would clear.
    await chrome.storage.local.set({ [RELOAD_HANDOFF_STORAGE_KEY]: { ...ownership, instanceId } });
    chrome.runtime.reload();
  } catch {
    showError("Couldn’t reload safely. Try again, or close any agent tabs before you restart your browser.");
  }
}

function renderReload(version) {
  els.update.classList.toggle("hidden", !version);
  els.updateText.textContent = version ? `Extension v${version} available` : "";
}

function render(status) {
  if (els.actions.classList.contains("hidden")) showError("");
  workerMissing = false;
  els.recovery.classList.add("hidden");
  els.actions.classList.remove("hidden");
  els.tabs.classList.remove("hidden");
  els.browser.textContent = status.browserName || "Chromium";
  const version = status.extensionVersion || manifestVersion;
  els.version.textContent = version ? `v${version}` : "";
  renderReload(status.reloadVersion);

  const online = Boolean(status.connected && status.relayConnected);
  els.pill.className = "pill";
  if (!online) {
    els.pill.classList.add("pill-offline");
    els.pill.textContent = status.connected ? "Waiting for MindRoom" : "Disconnected";
  } else if (status.paused) {
    els.pill.classList.add("pill-warn");
    els.pill.textContent = "Paused";
  } else {
    els.pill.classList.add("pill-ok");
    els.pill.textContent = "Connected";
  }

  els.pauseBtn.textContent = status.paused ? "Resume" : "Pause";
  const activeBrowser = online && status.isActivePeer;
  els.activateBtn.disabled = !online || activeBrowser;
  els.activateBtn.textContent = activeBrowser ? "Active Browser" : "Use This Browser";
  const active = status.activeTab;
  els.attachBtn.disabled = !online || status.paused || !active || active.agentPopup || !active.attachable || active.attached;
  const restricted = online && !status.paused && active && !active.attachable;
  els.attachBtn.textContent = active?.agentPopup ? "Refused Popup"
    : restricted ? "Restricted Page" : active?.attached ? "Active Tab Attached" : "Attach Active Tab";

  const attached = status.attachedTabs || [];
  const agentCount =
    typeof status.agentCreatedCount === "number"
      ? status.agentCreatedCount
      : attached.filter((tab) => tab.agentCreated).length;
  els.count.textContent = String(attached.length);
  els.closeAgentTabsBtn.classList.toggle("hidden", agentCount === 0);
  els.detachAllBtn.classList.toggle("hidden", attached.length === 0);
  els.empty.classList.toggle("hidden", attached.length > 0);
  els.list.replaceChildren();
  for (const tab of attached) {
    const li = document.createElement("li");
    li.className = "tab-item";
    const main = document.createElement("div");
    main.className = "tab-main";
    const title = document.createElement("span");
    title.className = "tab-title";
    title.textContent = tab.title || tab.url || `Tab ${tab.tabId}`;
    title.title = tab.url || "";
    main.append(title);
    if (tab.agentCreated) {
      const badge = document.createElement("span");
      badge.className = "tab-pill";
      badge.textContent = "Agent";
      main.append(badge);
    }
    const actions = document.createElement("div");
    actions.className = "tab-actions";
    if (tab.agentCreated) {
      const keep = document.createElement("button");
      keep.className = "link-btn";
      keep.type = "button";
      keep.textContent = "Keep";
      keep.addEventListener("click", () => sendAction("keepTab", { tabId: tab.tabId }));
      actions.append(keep);
    }
    const detach = document.createElement("button");
    detach.className = "link-btn";
    detach.type = "button";
    detach.textContent = "Detach";
    detach.addEventListener("click", () => sendAction("detachTab", { tabId: tab.tabId }));
    actions.append(detach);
    li.append(main, actions);
    els.list.append(li);
  }
}

els.attachBtn.addEventListener("click", () => sendAction("attachActiveTab"));
els.reloadBtn.addEventListener("click", () => sendAction("reloadExtension"));
els.recoverBtn.addEventListener("click", async () => {
  els.recoverBtn.disabled = true;
  showError("");
  try {
    const status = await requestStatus("getStatus");
    if (status) render(status);
    else await reloadWithoutWorker();
  } catch (err) {
    showError(err?.message || String(err));
  } finally {
    els.recoverBtn.disabled = false;
  }
});
els.pauseBtn.addEventListener("click", () => sendAction("togglePause"));
els.activateBtn.addEventListener("click", () => sendAction("activatePeer"));
els.closeAgentTabsBtn.addEventListener("click", () => sendAction("closeAgentTabs"));
els.detachAllBtn.addEventListener("click", () => sendAction("detachAll"));

chrome.runtime.onMessage?.addListener((message) => {
  if (message?.t === "hubInfoChanged") void sendAction("getStatus");
});
void sendAction("getStatus");
// The installer may update files while this popup is open, without a relay reconnect.
setInterval(async () => {
  if (els.recoverBtn.disabled) return;
  if (els.actions.classList.contains("hidden")) return sendAction("getStatus");
  try {
    const status = await requestStatus("checkReload");
    if (status && !workerMissing) renderReload(status.reloadVersion);
  } catch { /* The extension may be reloading. */ }
}, 2000);
