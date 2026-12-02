const els = {
  pill: document.getElementById("status-pill"),
  browser: document.getElementById("browser-label"),
  version: document.getElementById("version-label"),
  error: document.getElementById("error-banner"),
  attachBtn: document.getElementById("attach-btn"),
  pauseBtn: document.getElementById("pause-btn"),
  activateBtn: document.getElementById("activate-btn"),
  count: document.getElementById("attached-count"),
  closeAgentTabsBtn: document.getElementById("close-agent-tabs-btn"),
  detachAllBtn: document.getElementById("detach-all-btn"),
  list: document.getElementById("attached-list"),
  empty: document.getElementById("empty-tabs"),
};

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
  showError("");
  const response = await chrome.runtime.sendMessage({ action, ...extra });
  if (!response?.ok) {
    showError(response?.error || "Action failed.");
    return;
  }
  render(response.status);
}

function render(status) {
  els.browser.textContent = status.browserName || "Chromium";
  els.version.textContent = `v${status.extensionVersion || "1.1.0"}`;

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
  els.activateBtn.disabled = !online;
  const active = status.activeTab;
  els.attachBtn.disabled = !online || status.paused || !active || !active.attachable || active.attached;
  els.attachBtn.textContent = active?.attached ? "Active Tab Attached" : "Attach Active Tab";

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
els.pauseBtn.addEventListener("click", () => sendAction("togglePause"));
els.activateBtn.addEventListener("click", () => sendAction("activatePeer"));
els.closeAgentTabsBtn.addEventListener("click", () => sendAction("closeAgentTabs"));
els.detachAllBtn.addEventListener("click", () => sendAction("detachAll"));

sendAction("getStatus").catch((err) => showError(String(err)));
