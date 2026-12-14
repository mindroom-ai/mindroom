const els = {
  pill: document.getElementById("status-pill"),
  browser: document.getElementById("browser-label"),
  version: document.getElementById("version-label"),
  error: document.getElementById("error-banner"),
  update: document.getElementById("update-banner"),
  updateText: document.getElementById("update-text"),
  reloadBtn: document.getElementById("reload-btn"),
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

function showError(message) {
  if (!message) {
    els.error.textContent = "";
    els.error.classList.add("hidden");
    return;
  }
  els.error.textContent = message;
  els.error.classList.remove("hidden");
}

async function sendAction(action, extra = {}) {
  if (action !== "getStatus") showError("");
  try {
    const response = await chrome.runtime.sendMessage({ action, ...extra });
    if (!response?.ok) throw new Error(response?.error || "Action failed.");
    render(response.status);
  } catch (err) {
    showError(err?.message || String(err));
  }
}

function renderReload(version) {
  els.update.classList.toggle("hidden", !version);
  els.updateText.textContent = version ? `Extension v${version} available` : "";
}

function render(status) {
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
  try {
    const response = await chrome.runtime.sendMessage({ action: "checkReload" });
    if (response?.ok) renderReload(response.status.reloadVersion);
  } catch { /* The extension may be reloading. */ }
}, 2000);
