import { TAB_OWNERSHIP_STORAGE_KEY, INSTANCE_ID_STORAGE_KEY, RELOAD_HANDOFF_STORAGE_KEY, storedReloadState } from "./reload_handoff.js";

const HOST_NAME = "chat.mindroom.browser";
const DEBUGGER_VERSION = "1.3";
const KEEPALIVE_ALARM = "mindroom-keepalive";
const HEARTBEAT_INTERVAL_MS = 25_000;
const RECONNECT_BACKOFF_MS = [1000, 2000, 5000, 15_000, 30_000];
const CHUNK_THRESHOLD_BYTES = 512 * 1024;
const RAW_CHUNK_BYTES = 360 * 1024;
const MAX_REASSEMBLED_BYTES = 64 * 1024 * 1024;
const MAX_CONCURRENT_STREAMS = 16;
const CHUNK_STALE_MS = 30_000;
const MINDROOM_GROUP_TITLE = "MindRoom";
const MINDROOM_GROUP_COLOR = "blue";
const TAB_EDIT_RETRY_MS = 150;
const TAB_GROUP_ID_NONE = chrome.tabGroups?.TAB_GROUP_ID_NONE ?? -1;
const PAUSED_STORAGE_KEY = "mindroomPaused";
const localStorageArea = chrome.storage?.local;
const sessionStorageArea = chrome.storage?.session;
const BLOCKED_PREFIXES = [
  "chrome://", "brave://", "edge://", "vivaldi://", "devtools://", "chrome-extension://", "view-source:",
];

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const attachedTabs = new Set();
const pendingAttachments = new Map();
const agentCreatedTabs = new Map(); // In-memory ownership identities; only IDs are persisted.
const userKeptTabs = new Set();
const groupingTabs = new Set();
const agentTabGroupIds = new Map();
const windowGroupIds = new Map();
const windowGroupLocks = new Map();
const chunkStreams = new Map();

let port = null;
let instanceId;
let relayConnected = false;
let hubBundledVersion = null;
let isActivePeer = false;
let paused = false;
let browserName = "Chromium";
let reconnectAttempt = 0;
let reconnectTimer = null;
let heartbeatTimer = null;
let chunkBufferedBytes = 0;
let ownershipLoaded = false;
let ownershipLoadPromise = null;
let attachmentEpoch = 0;

function uint8ToBase64(bytes) {
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(offset, offset + 0x8000));
  }
  return btoa(binary);
}

function base64ToUint8(b64) {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) out[i] = binary.charCodeAt(i);
  return out;
}

async function detectBrowserName() {
  try {
    if (typeof navigator.brave?.isBrave === "function" && (await navigator.brave.isBrave())) return "Brave";
  } catch { /* fall through */ }
  const ua = navigator.userAgent || "";
  if (/\bEdg\//.test(ua)) return "Edge";
  if (/\bVivaldi\//.test(ua)) return "Vivaldi";
  if (/\bChrome\//.test(ua)) return "Chrome";
  return "Chromium";
}

function isAttachableUrl(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl) return false;
  const lower = rawUrl.toLowerCase();
  if (BLOCKED_PREFIXES.some((prefix) => lower.startsWith(prefix))) return false;
  if (lower === "about:blank" || lower.startsWith("about:blank?") || lower.startsWith("about:blank#")) return true;
  try {
    const parsed = new URL(rawUrl);
    if (!["http:", "https:", "file:"].includes(parsed.protocol)) return false;
    const host = parsed.hostname.toLowerCase();
    if (host === "chromewebstore.google.com") return false;
    return !(host === "chrome.google.com" && parsed.pathname.toLowerCase().startsWith("/webstore"));
  } catch {
    return false;
  }
}

function tabSummary(tab) {
  const url = tab.url || tab.pendingUrl || "";
  return {
    tabId: tab.id, windowId: tab.windowId, active: Boolean(tab.active),
    url, title: tab.title || "", attachable: isAttachableUrl(url), attached: attachedTabs.has(tab.id),
    agentCreated: agentCreatedTabs.has(tab.id),
    agentPopup: agentCreatedTabs.get(tab.id)?.popup === true,
  };
}

function requireExplicitlyAttachableTab(tab) {
  if (agentCreatedTabs.get(tab.id)?.popup) throw new Error("MindRoom cannot attach to a refused popup.");
  const url = tab.url || tab.pendingUrl || "";
  if (!isAttachableUrl(url)) throw new Error(`Cannot attach to restricted browser URL: ${url || "(empty)"}`);
}

function isAgentOwnedTab(tabId) {
  return agentCreatedTabs.has(tabId) && !userKeptTabs.has(tabId);
}

function tabOwnershipSnapshot() {
  return {
    agentCreatedTabs: Array.from(agentCreatedTabs.keys()),
    agentPopupTabs: Array.from(agentCreatedTabs, ([id, owner]) => owner.popup ? id : null).filter((id) => id !== null),
    userKeptTabs: Array.from(userKeptTabs),
    agentTabGroupIds: Array.from(agentTabGroupIds.entries()),
  };
}

async function persistTabOwnership() {
  try {
    await sessionStorageArea?.set({ [TAB_OWNERSHIP_STORAGE_KEY]: tabOwnershipSnapshot() });
  } catch { /* best-effort */ }
}

function clearTabOwnership(tabId) {
  const changed = [agentCreatedTabs.delete(tabId), agentTabGroupIds.delete(tabId), userKeptTabs.delete(tabId)].some(Boolean);
  if (changed) persistTabOwnership();
}

function ensureOwnershipLoaded() {
  if (ownershipLoaded) return Promise.resolve();
  return (ownershipLoadPromise ??= (async () => {
    const sessionKeys = [TAB_OWNERSHIP_STORAGE_KEY, INSTANCE_ID_STORAGE_KEY];
    if (!localStorageArea) sessionKeys.push(PAUSED_STORAGE_KEY);
    const [session, local] = await Promise.allSettled([
      sessionStorageArea?.get(sessionKeys),
      localStorageArea?.get([PAUSED_STORAGE_KEY, RELOAD_HANDOFF_STORAGE_KEY]),
    ]);
    const pauseState = localStorageArea ? local : session;
    paused = pauseState.status === "rejected" || pauseState.value?.[PAUSED_STORAGE_KEY] === true;
    if (paused) updateBadge();
    const stored = session.status === "fulfilled" ? session.value : undefined;
    const handoff = local.status === "fulfilled" ? local.value?.[RELOAD_HANDOFF_STORAGE_KEY] : undefined;
    const { ownership: saved, instanceId: savedId } = storedReloadState(stored, handoff);
    instanceId = typeof savedId === "string" && savedId ? savedId : crypto.randomUUID();
    if (handoff) {
      try { await localStorageArea.remove(RELOAD_HANDOFF_STORAGE_KEY); } catch { /* best-effort */ }
    }
    try {
      if (instanceId !== stored?.[INSTANCE_ID_STORAGE_KEY]) {
        await sessionStorageArea?.set({ [INSTANCE_ID_STORAGE_KEY]: instanceId });
      }
      if (!saved || typeof saved !== "object") return;
      const liveTabs = await chrome.tabs.query({});
      const liveGroupIds = new Map(
        (Array.isArray(liveTabs) ? liveTabs : []).filter((tab) => typeof tab?.id === "number").map((tab) => [tab.id, tab.groupId]),
      );
      let pruned = false;
      for (const id of Array.isArray(saved.userKeptTabs) ? saved.userKeptTabs : []) {
        if (typeof id !== "number" || !liveGroupIds.has(id)) pruned = true;
        else if (!agentCreatedTabs.has(id)) userKeptTabs.add(id);
      }
      const popupIds = new Set(Array.isArray(saved.agentPopupTabs) ? saved.agentPopupTabs : []);
      for (const id of Array.isArray(saved.agentCreatedTabs) ? saved.agentCreatedTabs : []) {
        if (typeof id !== "number" || !liveGroupIds.has(id)) pruned = true;
        else if (!userKeptTabs.has(id)) agentCreatedTabs.set(id, { popup: popupIds.has(id) });
      }
      for (const entry of Array.isArray(saved.agentTabGroupIds) ? saved.agentTabGroupIds : []) {
        const [id, gid] = Array.isArray(entry) ? entry : [];
        const liveGroupId = liveGroupIds.get(id);
        if (typeof id !== "number" || typeof gid !== "number" || !liveGroupIds.has(id) || !isAgentOwnedTab(id)) pruned = true;
        else if (!agentTabGroupIds.has(id)) {
          // The worker may have missed tabs.onUpdated when the tab left its group.
          if (gid !== TAB_GROUP_ID_NONE && typeof liveGroupId === "number" && liveGroupId !== gid) {
            promoteAgentTab(id, { persist: false });
            pruned = true;
          } else agentTabGroupIds.set(id, gid);
        }
      }
      if (pruned || handoff) await persistTabOwnership();
    } catch { /* best-effort */ }
  })().finally(() => { ownershipLoaded = true; }));
}

function supportsTabGroups() {
  return typeof chrome.tabs?.group === "function" && typeof chrome.tabGroups?.update === "function";
}

function isTabsNotEditableError(err) {
  const msg = err instanceof Error ? err.message : String(err ?? "");
  return /tabs cannot be edited right now/i.test(msg);
}

async function withTabEditRetry(fn) {
  try {
    return await fn();
  } catch (err) {
    if (!isTabsNotEditableError(err)) throw err;
    await new Promise((resolve) => setTimeout(resolve, TAB_EDIT_RETRY_MS));
    return await fn();
  }
}

async function isNormalWindow(windowId) {
  if (typeof windowId !== "number") return false;
  if (typeof chrome.windows?.get !== "function") return true;
  try {
    const win = await chrome.windows.get(windowId);
    return !win?.type || win.type === "normal";
  } catch {
    return true;
  }
}

async function findExistingMindRoomGroup(windowId) {
  const cached = windowGroupIds.get(windowId);
  if (typeof cached === "number") return cached;
  if (typeof chrome.tabGroups?.query !== "function") return null;
  try {
    const groups = await chrome.tabGroups.query({ windowId, title: MINDROOM_GROUP_TITLE });
    const match = Array.isArray(groups) ? groups.find((g) => typeof g?.id === "number") : null;
    if (match) {
      windowGroupIds.set(windowId, match.id);
      return match.id;
    }
  } catch { /* best-effort */ }
  return null;
}

async function groupAgentTabImpl(tabId, windowId) {
  if (!isAgentOwnedTab(tabId)) return;
  if (!(await isNormalWindow(windowId))) return;
  if (!isAgentOwnedTab(tabId)) return;
  try {
    const existingGroupId = await findExistingMindRoomGroup(windowId);
    if (!isAgentOwnedTab(tabId)) return;
    if (typeof existingGroupId === "number") {
      try {
        const gid = await withTabEditRetry(() => (
          isAgentOwnedTab(tabId) ? chrome.tabs.group({ groupId: existingGroupId, tabIds: [tabId] }) : null
        ));
        if (typeof gid === "number") {
          windowGroupIds.set(windowId, gid);
          if (isAgentOwnedTab(tabId)) { agentTabGroupIds.set(tabId, gid); persistTabOwnership(); }
        }
        return;
      } catch (err) {
        if (isTabsNotEditableError(err)) return;
        if (windowGroupIds.get(windowId) === existingGroupId) windowGroupIds.delete(windowId);
      }
    }
    if (!isAgentOwnedTab(tabId)) return;
    const createdGroupId = await withTabEditRetry(() => (
      isAgentOwnedTab(tabId) ? chrome.tabs.group({ tabIds: [tabId] }) : null
    ));
    if (typeof createdGroupId === "number") {
      windowGroupIds.set(windowId, createdGroupId);
      if (isAgentOwnedTab(tabId)) { agentTabGroupIds.set(tabId, createdGroupId); persistTabOwnership(); }
      await withTabEditRetry(() =>
        chrome.tabGroups.update(createdGroupId, { title: MINDROOM_GROUP_TITLE, color: MINDROOM_GROUP_COLOR }),
      ).catch(() => {});
    }
  } catch {
    // Best-effort: browsers without tabGroups, popup windows, or drag races never fail tab creation.
  }
}

function groupAgentTab(tabId, windowId) {
  if (!supportsTabGroups() || typeof tabId !== "number" || typeof windowId !== "number") {
    return Promise.resolve();
  }
  groupingTabs.add(tabId);
  const prev = windowGroupLocks.get(windowId) || Promise.resolve();
  const next = prev
    .then(() => groupAgentTabImpl(tabId, windowId))
    .catch(() => {})
    .finally(() => {
      groupingTabs.delete(tabId);
      if (windowGroupLocks.get(windowId) === next) windowGroupLocks.delete(windowId);
    });
  windowGroupLocks.set(windowId, next);
  return next;
}

function promoteAgentTab(tabId, { persist = true } = {}) {
  if (!agentCreatedTabs.delete(tabId)) return false;
  agentTabGroupIds.delete(tabId);
  userKeptTabs.add(tabId);
  if (persist) persistTabOwnership();
  return true;
}

async function keepTab(tabId) {
  if (typeof tabId !== "number") return;
  const wasAgentTab = agentCreatedTabs.delete(tabId);
  agentTabGroupIds.delete(tabId);
  userKeptTabs.add(tabId);
  persistTabOwnership();
  if (wasAgentTab && typeof chrome.tabs?.ungroup === "function") {
    try {
      await withTabEditRetry(() => chrome.tabs.ungroup(tabId));
    } catch { /* best-effort */ }
  }
}

async function removeTab(tabId) {
  try {
    await chrome.tabs.remove(tabId);
  } catch (err) {
    if ((err?.message ?? err) !== `No tab with id: ${tabId}.`) throw err;
  }
  clearTabOwnership(tabId);
  groupingTabs.delete(tabId);
  retireAttachment(tabId);
  if (attachedTabs.delete(tabId)) { updateBadge(); emitStateChanged(); }
}

async function removeOwnedTabs(candidates) {
  const results = await Promise.all(candidates.map(async ([tabId, owner]) => {
    if (agentCreatedTabs.get(tabId) !== owner || !isAgentOwnedTab(tabId) ||
        attachedTabs.has(tabId) || pendingAttachments.get(tabId)?.retired === false) return null;
    try {
      await removeTab(tabId);
    } catch { return null; } // Keep ownership so guards are restored on reconnect.
    return tabId;
  }));
  await persistTabOwnership();
  return { removedTabIds: results.filter((tabId) => tabId !== null) };
}

async function closeAgentTabs() {
  const candidates = Array.from(agentCreatedTabs);
  const detachedIds = [];
  for (const [tabId] of candidates) {
    if (!isAgentOwnedTab(tabId)) continue;
    retireAttachment(tabId);
    if (attachedTabs.delete(tabId)) detachedIds.push(tabId);
  }
  if (detachedIds.length > 0) {
    updateBadge();
    emitStateChanged();
    await Promise.all(detachedIds.map(detachDebugger));
    for (const tabId of detachedIds) {
      sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [{ tabId }, "canceled_by_user"] });
    }
  }
  return removeOwnedTabs(candidates);
}

function parseDebuggerError(err) {
  const raw = err instanceof Error ? err.message : String(err ?? "Debugger command failed");
  for (const candidate of [raw, raw.slice(raw.indexOf("{"), raw.lastIndexOf("}") + 1)]) {
    if (!candidate) continue;
    try {
      const parsed = JSON.parse(candidate);
      if (parsed && typeof parsed === "object" && typeof parsed.code === "number") {
        return { code: parsed.code, message: typeof parsed.message === "string" ? parsed.message : raw };
      }
    } catch { /* ignore */ }
  }
  return { code: -32000, message: raw };
}

function updateBadge() {
  let text = "";
  let color = "#6b7280";
  if (port && relayConnected) {
    if (paused) { text = "II"; color = "#d97706"; }
    else if (attachedTabs.size > 0) { text = String(attachedTabs.size); color = "#2563eb"; }
    else { text = "ON"; color = "#16a34a"; }
  }
  chrome.action.setBadgeText({ text }).catch(() => {});
  chrome.action.setBadgeBackgroundColor({ color }).catch(() => {});
}

function sendMessage(message) {
  if (!port) return;
  try {
    const rawBytes = encoder.encode(JSON.stringify(message));
    if (rawBytes.byteLength <= CHUNK_THRESHOLD_BYTES) {
      port.postMessage(message);
      return;
    }
    const total = Math.ceil(rawBytes.byteLength / RAW_CHUNK_BYTES);
    const id = crypto.randomUUID();
    for (let i = 0; i < total; i += 1) {
      const slice = rawBytes.subarray(i * RAW_CHUNK_BYTES, (i + 1) * RAW_CHUNK_BYTES);
      port.postMessage({ t: "chunk", id, i, n: total, d: uint8ToBase64(slice) });
    }
  } catch {
    handlePortDisconnect();
  }
}

function reassembleChunk(msg) {
  const now = Date.now();
  for (const [sid, s] of chunkStreams.entries()) {
    if (now - s.updatedAt > CHUNK_STALE_MS) {
      chunkBufferedBytes = Math.max(0, chunkBufferedBytes - s.bytes);
      chunkStreams.delete(sid);
    }
  }
  const { id, i, n, d } = msg;
  if (typeof id !== "string" || !id || !Number.isInteger(n) || n < 1 || n > 256 || !Number.isInteger(i) || i < 0 || i >= n || typeof d !== "string") {
    return null;
  }
  let chunkBytes;
  try { chunkBytes = base64ToUint8(d); } catch { return null; }
  let stream = chunkStreams.get(id);
  if (!stream) {
    if (chunkStreams.size >= MAX_CONCURRENT_STREAMS) return null;
    stream = { total: n, parts: new Array(n), received: 0, bytes: 0, updatedAt: now };
    chunkStreams.set(id, stream);
  }
  if (stream.total !== n || stream.parts[i] !== undefined) return null;
  if (stream.bytes + chunkBytes.byteLength > MAX_REASSEMBLED_BYTES || chunkBufferedBytes + chunkBytes.byteLength > MAX_REASSEMBLED_BYTES) {
    chunkBufferedBytes = Math.max(0, chunkBufferedBytes - stream.bytes);
    chunkStreams.delete(id);
    return null;
  }
  stream.parts[i] = chunkBytes;
  stream.received += 1;
  stream.bytes += chunkBytes.byteLength;
  stream.updatedAt = now;
  chunkBufferedBytes += chunkBytes.byteLength;
  if (stream.received < stream.total) return null;
  chunkStreams.delete(id);
  chunkBufferedBytes = Math.max(0, chunkBufferedBytes - stream.bytes);
  const merged = new Uint8Array(stream.bytes);
  let offset = 0;
  for (const part of stream.parts) {
    merged.set(part, offset);
    offset += part.byteLength;
  }
  try { return JSON.parse(decoder.decode(merged)); } catch { return null; }
}

function emitStateChanged() {
  if (!port || !relayConnected) return;
  sendMessage({
    t: "event",
    method: "extension.stateChanged",
    params: [{ paused, attachedTabIds: Array.from(attachedTabs) }],
  });
}

async function sendHello() {
  await ensureOwnershipLoaded();
  browserName = await detectBrowserName();
  sendMessage({
    t: "hello",
    browserName,
    userAgent: navigator.userAgent || "",
    extensionVersion: chrome.runtime.getManifest().version,
    instanceId,
    paused,
    attachedTabIds: Array.from(attachedTabs),
  });
}

function retireAttachment(tabId) {
  const pending = pendingAttachments.get(tabId);
  if (pending) pending.retired = true;
  return pending;
}

function detachDebugger(tabId) {
  const cleanup = chrome.debugger.detach({ tabId }).catch(() => {});
  const pending = pendingAttachments.get(tabId);
  if (pending) pending.cleanup = cleanup;
  return cleanup;
}

function requireAttachmentEpoch(epoch, work) {
  if (epoch !== attachmentEpoch || work?.retired) throw new Error("Browser attachment setup was retired.");
}

async function attachTabDebugger(tabId, epoch = attachmentEpoch) {
  requireAttachmentEpoch(epoch);
  // A subsequent attachment supersedes any predecessor's removal candidate, even if it detaches again.
  if (agentCreatedTabs.has(tabId)) agentCreatedTabs.set(tabId, { ...agentCreatedTabs.get(tabId) });
  const pending = pendingAttachments.get(tabId);
  if (pending) {
    if (!pending.retired) return pending.result;
    // Finish retiring the old Chrome attachment before allowing another on the same tab.
    await pending.result.catch(() => {});
    return attachTabDebugger(tabId, epoch);
  }
  const work = { retired: false };
  pendingAttachments.set(tabId, work);
  work.result = (async () => {
    try {
      if (!attachedTabs.has(tabId)) {
        await chrome.debugger.attach({ tabId }, DEBUGGER_VERSION);
        if (work.retired) await detachDebugger(tabId);
        requireAttachmentEpoch(epoch, work);
        attachedTabs.add(tabId);
        updateBadge();
        emitStateChanged();
      }
      requireAttachmentEpoch(epoch, work);
      const info = await chrome.debugger.sendCommand({ tabId }, "Target.getTargetInfo", {});
      requireAttachmentEpoch(epoch, work);
      await chrome.debugger.sendCommand({ tabId }, "Emulation.setFocusEmulationEnabled", { enabled: true }).catch(() => {});
      requireAttachmentEpoch(epoch, work);
      return info?.targetInfo || {};
    } catch (err) {
      if (!work.retired && attachedTabs.delete(tabId)) {
        updateBadge();
        emitStateChanged();
        await detachDebugger(tabId);
      }
      throw err;
    } finally {
      if (work.cleanup) await work.cleanup;
      pendingAttachments.delete(tabId);
    }
  })();
  return work.result;
}

async function detachTabDebugger(tabId, notifyHub = false) {
  const pending = retireAttachment(tabId);
  const wasAttached = attachedTabs.delete(tabId);
  updateBadge();
  if (wasAttached) emitStateChanged();
  if (wasAttached || !pending) await detachDebugger(tabId);
  if (notifyHub && wasAttached) {
    sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [{ tabId }, "canceled_by_user"] });
  }
}

async function detachAllTabs(notifyHub = false, { closeAgentTabs: shouldCloseAgentTabs = false } = {}) {
  const candidates = shouldCloseAgentTabs && !paused ? Array.from(agentCreatedTabs) : null;
  attachmentEpoch += 1;
  for (const pending of pendingAttachments.values()) pending.retired = true;
  const tabIds = Array.from(attachedTabs);
  attachedTabs.clear();
  updateBadge();
  if (tabIds.length > 0) emitStateChanged();
  await Promise.all(tabIds.map(detachDebugger));
  if (notifyHub) {
    for (const tabId of tabIds) {
      sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [{ tabId }, "canceled_by_user"] });
    }
  }
  return candidates && !paused ? removeOwnedTabs(candidates) : { removedTabIds: [] };
}

async function activateTabAndWindow(tabId) {
  const tab = await chrome.tabs.update(tabId, { active: true });
  if (tab && typeof tab.windowId === "number") {
    await chrome.windows.update(tab.windowId, { focused: true }).catch(() => {});
  }
}

// Keep in sync with _PAUSED_RPC_METHODS in browser_extension_hub.py.
const PAUSED_RPC_METHODS = new Set([
  "tabs.create", "tabs.attach", "tabs.keep", "tabs.remove", "tabs.activate", "debugger.sendCommand",
]);

async function handleRpc(method, params = {}) {
  const epoch = attachmentEpoch;
  await ensureOwnershipLoaded();
  if (paused && PAUSED_RPC_METHODS.has(method)) throw new Error("MindRoom Browser Control is paused.");
  switch (method) {
    case "tabs.list":
      return (await chrome.tabs.query({})).filter((tab) => typeof tab.id === "number").map(tabSummary);
    case "tabs.create": {
      requireAttachmentEpoch(epoch);
      const url = typeof params.url === "string" && params.url ? params.url : "about:blank";
      if (!isAttachableUrl(url)) throw new Error(`Cannot create a tab with restricted browser URL: ${url}`);
      const tab = await chrome.tabs.create({ url, active: params.active === true });
      if (typeof tab.id !== "number") throw new Error("Failed to create browser tab.");
      agentCreatedTabs.set(tab.id, { popup: false });
      agentTabGroupIds.delete(tab.id);
      userKeptTabs.delete(tab.id);
      persistTabOwnership();
      requireAttachmentEpoch(epoch);
      await groupAgentTab(tab.id, tab.windowId);
      const targetInfo = await attachTabDebugger(tab.id, epoch);
      return { tabId: tab.id, windowId: tab.windowId, targetInfo, agentCreated: isAgentOwnedTab(tab.id) };
    }
    case "tabs.attach": {
      const tab = await chrome.tabs.get(params.tabId);
      requireExplicitlyAttachableTab(tab);
      const targetInfo = await attachTabDebugger(params.tabId, epoch);
      return { tabId: params.tabId, targetInfo, agentCreated: agentCreatedTabs.has(params.tabId) };
    }
    case "tabs.detach": {
      const { tabId } = params;
      const owner = !paused && params.closeAgentTab === true && agentCreatedTabs.get(tabId);
      await detachTabDebugger(tabId);
      return owner && !paused ? removeOwnedTabs([[tabId, owner]]) : {};
    }
    case "tabs.detachAll":
      return detachAllTabs(false, { closeAgentTabs: params?.closeAgentTabs === true });
    case "tabs.keep":
      await keepTab(params.tabId);
      return {};
    case "tabs.remove":
      await removeTab(params.tabId);
      return {};
    case "tabs.activate":
      await activateTabAndWindow(params.tabId);
      return {};
    case "tabs.getWindow": {
      const tab = await chrome.tabs.get(params.tabId);
      const win = await chrome.windows.get(tab.windowId);
      return {
        windowId: win.id,
        bounds: { left: win.left ?? 0, top: win.top ?? 0, width: win.width ?? 0, height: win.height ?? 0, windowState: win.state ?? "normal" },
      };
    }
    case "debugger.sendCommand": {
      const { tabId, sessionId, method: cdpMethod, params: cdpParams } = params;
      const debuggee = sessionId ? { tabId, sessionId } : { tabId };
      return (await chrome.debugger.sendCommand(debuggee, cdpMethod, cdpParams || {})) ?? {};
    }
    default:
      throw new Error(`Unknown RPC method: ${method}`);
  }
}

function updateHubInfo(message = {}) {
  hubBundledVersion = typeof message.bundledExtensionVersion === "string" ? message.bundledExtensionVersion : null;
  isActivePeer = message.activePeer === true;
  chrome.runtime.sendMessage?.({ t: "hubInfoChanged" })?.catch(() => {});
}

async function handleIncomingMessage(rawMessage) {
  if (!rawMessage || typeof rawMessage !== "object") return;
  const message = rawMessage.t === "chunk" ? reassembleChunk(rawMessage) : rawMessage;
  if (!message || typeof message !== "object") return;
  if (message.t === "pong") { reconnectAttempt = 0; return; }
  if (message.t === "relay_status") {
    relayConnected = Boolean(message.connected);
    updateBadge();
    if (relayConnected) { reconnectAttempt = 0; await sendHello(); }
    else { updateHubInfo(); await detachAllTabs(); }
    return;
  }
  if (message.t === "hub_info") {
    if (relayConnected) updateHubInfo(message);
    return;
  }
  if (message.t === "req") {
    try {
      sendMessage({ t: "res", id: message.id, result: await handleRpc(message.method, message.params) });
    } catch (err) {
      sendMessage({ t: "res", id: message.id, error: parseDebuggerError(err) });
    }
  }
}

function scheduleReconnect() {
  if (reconnectTimer !== null || port !== null) return;
  const delay = RECONNECT_BACKOFF_MS[Math.min(reconnectAttempt, RECONNECT_BACKOFF_MS.length - 1)];
  reconnectAttempt += 1;
  reconnectTimer = setTimeout(() => { reconnectTimer = null; connectNative(); }, delay);
}

function handlePortDisconnect() {
  if (heartbeatTimer !== null) { clearInterval(heartbeatTimer); heartbeatTimer = null; }
  if (reconnectTimer !== null) { clearTimeout(reconnectTimer); reconnectTimer = null; }
  port = null;
  relayConnected = false;
  updateHubInfo();
  chunkStreams.clear();
  chunkBufferedBytes = 0;
  detachAllTabs().catch(() => {});
  updateBadge();
  scheduleReconnect();
}

function connectNative() {
  if (reconnectTimer !== null) { clearTimeout(reconnectTimer); reconnectTimer = null; }
  if (port !== null) return;
  try {
    const nextPort = chrome.runtime.connectNative(HOST_NAME);
    port = nextPort;
    nextPort.onMessage.addListener((msg) => { handleIncomingMessage(msg).catch(() => {}); });
    nextPort.onDisconnect.addListener(() => { void chrome.runtime.lastError; if (port === nextPort) handlePortDisconnect(); });
    heartbeatTimer = setInterval(() => sendMessage({ t: "ping", ts: Date.now() }), HEARTBEAT_INTERVAL_MS);
    sendHello().catch(() => {});
    updateBadge();
  } catch {
    port = null;
    relayConnected = false;
    updateBadge();
    scheduleReconnect();
  }
}

function ensureKeepaliveAlarm() {
  chrome.alarms.create(KEEPALIVE_ALARM, { periodInMinutes: 1 });
}

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === KEEPALIVE_ALARM && port === null) connectNative();
});
chrome.runtime.onStartup.addListener(() => { ensureKeepaliveAlarm(); connectNative(); });
chrome.runtime.onInstalled.addListener(() => { ensureKeepaliveAlarm(); connectNative(); });

chrome.debugger.onEvent.addListener((source, method, params) => {
  sendMessage({ t: "event", method: "chrome.debugger.onEvent", params: [source, method, params ?? {}] });
});
chrome.debugger.onDetach.addListener((source, reason) => {
  retireAttachment(source.tabId);
  if (typeof source.tabId === "number" && attachedTabs.delete(source.tabId)) { updateBadge(); emitStateChanged(); }
  sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [source, reason] });
});
chrome.tabs.onCreated.addListener(async (tab) => {
  if (typeof tab.id !== "number") return;
  const epoch = attachmentEpoch;
  if (!ownershipLoaded) await ensureOwnershipLoaded();
  const url = tab.url || tab.pendingUrl || "";
  const attachableOpener = epoch === attachmentEpoch && !paused && typeof tab.openerTabId === "number" && attachedTabs.has(tab.openerTabId);
  const canAttachPopup = attachableOpener && (!url || isAttachableUrl(url));
  // Ownership is independent of permissions to attach, group, or close the popup right now.
  const fromAgentTab = isAgentOwnedTab(tab.openerTabId);
  if (fromAgentTab) {
    agentCreatedTabs.set(tab.id, { popup: true });
    agentTabGroupIds.delete(tab.id);
    userKeptTabs.delete(tab.id);
    persistTabOwnership();
  }
  sendMessage({ t: "event", method: "chrome.tabs.onCreated", params: [tabSummary(tab)] });
  if (!canAttachPopup) return;
  if (fromAgentTab && typeof tab.windowId === "number") {
    void groupAgentTab(tab.id, tab.windowId);
  }
  attachTabDebugger(tab.id, epoch)
    .then((targetInfo) => {
      requireAttachmentEpoch(epoch);
      sendMessage({
        t: "event",
        method: "chrome.tabs.onPopupAttached",
        params: [{ tabId: tab.id, openerTabId: tab.openerTabId, targetInfo, agentCreated: agentCreatedTabs.has(tab.id) }],
      });
    })
    .catch(() => {});
});
chrome.tabs.onUpdated?.addListener(async (tabId, changeInfo) => {
  if (typeof changeInfo?.groupId !== "number") return;
  if (!ownershipLoaded) await ensureOwnershipLoaded();
  if (!agentCreatedTabs.has(tabId) || groupingTabs.has(tabId)) return;
  const knownGroupId = agentTabGroupIds.get(tabId);
  if (typeof knownGroupId !== "number" || knownGroupId === TAB_GROUP_ID_NONE) return;
  if (changeInfo.groupId !== knownGroupId) {
    promoteAgentTab(tabId);
  }
});
chrome.tabs.onRemoved.addListener(async (tabId) => {
  retireAttachment(tabId);
  if (!ownershipLoaded) await ensureOwnershipLoaded();
  clearTabOwnership(tabId);
  groupingTabs.delete(tabId);
  if (attachedTabs.delete(tabId)) { updateBadge(); emitStateChanged(); }
  sendMessage({ t: "event", method: "chrome.tabs.onRemoved", params: [tabId] });
});
chrome.tabGroups?.onRemoved?.addListener(async (group) => {
  const removedId = typeof group === "number" ? group : group?.id;
  if (typeof removedId !== "number") return;
  if (!ownershipLoaded) await ensureOwnershipLoaded();
  for (const [winId, gid] of windowGroupIds.entries()) {
    if (gid === removedId) windowGroupIds.delete(winId);
  }
  let changed = false;
  for (const [tabId, gid] of agentTabGroupIds.entries()) {
    if (gid === removedId) { agentTabGroupIds.delete(tabId); changed = true; }
  }
  if (changed) persistTabOwnership();
});

function isNewerVersion(candidate, current) {
  if (typeof candidate !== "string" || !/^(0|[1-9]\d{0,4})(\.(0|[1-9]\d{0,4})){0,3}$/.test(candidate)) return false;
  const next = candidate.split(".").map(Number);
  if (next.some((part) => part > 65535)) return false;
  const running = current.split(".").map(Number);
  for (let i = 0; i < 4; i++) {
    const diff = (next[i] ?? 0) - (running[i] ?? 0);
    if (diff) return diff > 0;
  }
  return false;
}

async function availableReloadVersion() {
  const running = chrome.runtime.getManifest();
  if (!running.key) return null;
  try {
    // getSelf needs no management permission. Store installs update through the browser.
    if ((await chrome.management.getSelf()).installType !== "development") return null;
    // Chat and the CLI can each replace this file while Chromium still runs the cached manifest.
    const response = await fetch(chrome.runtime.getURL("manifest.json"), { cache: "no-store" });
    if (!response.ok) return null;
    const staged = await response.json();
    if (staged?.manifest_version === 3 && staged.key === running.key && isNewerVersion(staged.version, running.version)) {
      return staged.version;
    }
  } catch { /* The staged manifest may be absent or incomplete during installation. */ }
  return null;
}

async function buildPopupStatus() {
  await ensureOwnershipLoaded();
  const allTabs = await chrome.tabs.query({});
  const attachedList = allTabs.filter((tab) => typeof tab.id === "number" && attachedTabs.has(tab.id)).map(tabSummary);
  const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const extensionVersion = chrome.runtime.getManifest().version;
  return {
    connected: port !== null, relayConnected, paused, browserName,
    extensionVersion, bundledExtensionVersion: hubBundledVersion,
    reloadVersion: await availableReloadVersion(), isActivePeer,
    attachedTabs: attachedList,
    agentCreatedCount: agentCreatedTabs.size,
    activeTab: activeTab && typeof activeTab.id === "number" ? tabSummary(activeTab) : null,
  };
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const epoch = attachmentEpoch;
  (async () => {
    await ensureOwnershipLoaded();
    switch (message?.action) {
      case "getStatus":
        updateBadge(); // Restore the badge if the popup cleared it while the worker was unreachable.
        return await buildPopupStatus();
      case "checkReload":
        return { reloadVersion: await availableReloadVersion() };
      case "togglePause": {
        paused = !paused;
        try { await (localStorageArea ?? sessionStorageArea)?.set({ [PAUSED_STORAGE_KEY]: paused }); } catch { /* best-effort */ }
        if (paused) await detachAllTabs(true);
        emitStateChanged();
        updateBadge();
        return await buildPopupStatus();
      }
      case "attachActiveTab": {
        if (!port || !relayConnected) throw new Error("MindRoom Desktop is not connected.");
        if (paused) throw new Error("Resume MindRoom Browser Control before attaching a tab.");
        const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!activeTab || typeof activeTab.id !== "number") throw new Error("No active tab found.");
        requireExplicitlyAttachableTab(activeTab);
        const targetInfo = await attachTabDebugger(activeTab.id, epoch);
        requireAttachmentEpoch(epoch);
        sendMessage({
          t: "event",
          method: "extension.userAttachTab",
          params: [{ tabId: activeTab.id, targetInfo, agentCreated: agentCreatedTabs.has(activeTab.id) }],
        });
        return await buildPopupStatus();
      }
      case "detachTab":
        if (typeof message.tabId === "number") {
          promoteAgentTab(message.tabId);
          await detachTabDebugger(message.tabId, true);
        }
        return await buildPopupStatus();
      case "keepTab":
        await keepTab(message.tabId);
        return await buildPopupStatus();
      case "closeAgentTabs":
        await closeAgentTabs();
        return await buildPopupStatus();
      case "detachAll":
        await detachAllTabs(true);
        return await buildPopupStatus();
      case "activatePeer":
        if (!port || !relayConnected) throw new Error("MindRoom Desktop is not connected.");
        sendMessage({ t: "event", method: "extension.activatePeer", params: [] });
        return await buildPopupStatus();
      case "reloadExtension":
        if (!await availableReloadVersion()) throw new Error("No update is staged for this extension.");
        if (!localStorageArea) throw new Error("Cannot safely reload without local extension storage.");
        await localStorageArea.set({
          [PAUSED_STORAGE_KEY]: paused,
          [RELOAD_HANDOFF_STORAGE_KEY]: { ...tabOwnershipSnapshot(), instanceId },
        });
        chrome.runtime.reload();
        return await buildPopupStatus();
      default:
        throw new Error(`Unknown popup action: ${message?.action}`);
    }
  })()
    .then((status) => sendResponse({ ok: true, status }))
    .catch((err) => sendResponse({ ok: false, error: err instanceof Error ? err.message : String(err) }));
  return true;
});

ensureKeepaliveAlarm();
connectNative();
