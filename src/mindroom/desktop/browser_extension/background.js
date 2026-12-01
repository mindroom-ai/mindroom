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
const BLOCKED_PREFIXES = [
  "chrome://", "brave://", "edge://", "vivaldi://", "devtools://", "chrome-extension://", "view-source:",
];

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const instanceId = crypto.randomUUID();
const attachedTabs = new Set();
const chunkStreams = new Map();

let port = null;
let relayConnected = false;
let paused = false;
let browserName = "Chromium";
let reconnectAttempt = 0;
let reconnectTimer = null;
let heartbeatTimer = null;
let chunkBufferedBytes = 0;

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
  };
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

async function attachTabDebugger(tabId) {
  if (!attachedTabs.has(tabId)) {
    await chrome.debugger.attach({ tabId }, DEBUGGER_VERSION);
    attachedTabs.add(tabId);
    updateBadge();
    emitStateChanged();
  }
  try {
    const info = await chrome.debugger.sendCommand({ tabId }, "Target.getTargetInfo", {});
    await chrome.debugger.sendCommand({ tabId }, "Emulation.setFocusEmulationEnabled", { enabled: true }).catch(() => {});
    return info?.targetInfo || {};
  } catch (err) {
    if (attachedTabs.delete(tabId)) { updateBadge(); emitStateChanged(); }
    await chrome.debugger.detach({ tabId }).catch(() => {});
    throw err;
  }
}

async function detachTabDebugger(tabId, notifyHub = false) {
  const wasAttached = attachedTabs.delete(tabId);
  updateBadge();
  if (wasAttached) emitStateChanged();
  await chrome.debugger.detach({ tabId }).catch(() => {});
  if (notifyHub && wasAttached) {
    sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [{ tabId }, "canceled_by_user"] });
  }
}

async function detachAllTabs(notifyHub = false) {
  const tabIds = Array.from(attachedTabs);
  attachedTabs.clear();
  updateBadge();
  if (tabIds.length > 0) emitStateChanged();
  await Promise.all(tabIds.map((tabId) => chrome.debugger.detach({ tabId }).catch(() => {})));
  if (notifyHub) {
    for (const tabId of tabIds) {
      sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [{ tabId }, "canceled_by_user"] });
    }
  }
}

async function activateTabAndWindow(tabId) {
  const tab = await chrome.tabs.update(tabId, { active: true });
  if (tab && typeof tab.windowId === "number") {
    await chrome.windows.update(tab.windowId, { focused: true }).catch(() => {});
  }
}

async function handleRpc(method, params = {}) {
  switch (method) {
    case "tabs.list":
      return (await chrome.tabs.query({})).filter((tab) => typeof tab.id === "number").map(tabSummary);
    case "tabs.create": {
      if (paused) throw new Error("MindRoom Browser Control is paused.");
      const url = typeof params.url === "string" && params.url ? params.url : "about:blank";
      const tab = await chrome.tabs.create({ url, active: params.active === true });
      if (typeof tab.id !== "number") throw new Error("Failed to create browser tab.");
      return { tabId: tab.id, windowId: tab.windowId, targetInfo: await attachTabDebugger(tab.id) };
    }
    case "tabs.attach": {
      if (paused) throw new Error("MindRoom Browser Control is paused.");
      const tab = await chrome.tabs.get(params.tabId);
      const url = tab.url || tab.pendingUrl || "";
      if (!isAttachableUrl(url)) throw new Error(`Cannot attach to restricted browser URL: ${url || "(empty)"}`);
      return { tabId: params.tabId, targetInfo: await attachTabDebugger(params.tabId) };
    }
    case "tabs.detach":
      await detachTabDebugger(params.tabId);
      return {};
    case "tabs.detachAll":
      await detachAllTabs();
      return {};
    case "tabs.remove":
      if (attachedTabs.delete(params.tabId)) { updateBadge(); emitStateChanged(); }
      await chrome.tabs.remove(params.tabId);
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

async function handleIncomingMessage(rawMessage) {
  if (!rawMessage || typeof rawMessage !== "object") return;
  const message = rawMessage.t === "chunk" ? reassembleChunk(rawMessage) : rawMessage;
  if (!message || typeof message !== "object") return;
  if (message.t === "pong") { reconnectAttempt = 0; return; }
  if (message.t === "relay_status") {
    relayConnected = Boolean(message.connected);
    if (relayConnected) { reconnectAttempt = 0; await sendHello(); }
    else { await detachAllTabs(); }
    updateBadge();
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
  chunkStreams.clear();
  chunkBufferedBytes = 0;
  detachAllTabs().catch(() => {});
  updateBadge();
  scheduleReconnect();
}

function connectNative() {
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
  if (typeof source.tabId === "number" && attachedTabs.delete(source.tabId)) { updateBadge(); emitStateChanged(); }
  sendMessage({ t: "event", method: "chrome.debugger.onDetach", params: [source, reason] });
});
chrome.tabs.onCreated.addListener((tab) => {
  if (typeof tab.id !== "number") return;
  sendMessage({ t: "event", method: "chrome.tabs.onCreated", params: [tabSummary(tab)] });
  if (paused || typeof tab.openerTabId !== "number" || !attachedTabs.has(tab.openerTabId)) {
    return;
  }
  const url = tab.url || tab.pendingUrl || "";
  if (url && !isAttachableUrl(url)) return;
  attachTabDebugger(tab.id)
    .then((targetInfo) => {
      sendMessage({
        t: "event",
        method: "chrome.tabs.onPopupAttached",
        params: [{ tabId: tab.id, openerTabId: tab.openerTabId, targetInfo }],
      });
    })
    .catch(() => {});
});
chrome.tabs.onRemoved.addListener((tabId) => {
  if (attachedTabs.delete(tabId)) { updateBadge(); emitStateChanged(); }
  sendMessage({ t: "event", method: "chrome.tabs.onRemoved", params: [tabId] });
});

async function buildPopupStatus() {
  const allTabs = await chrome.tabs.query({});
  const attachedList = allTabs.filter((tab) => typeof tab.id === "number" && attachedTabs.has(tab.id)).map(tabSummary);
  const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return {
    connected: port !== null, relayConnected, paused, browserName,
    extensionVersion: chrome.runtime.getManifest().version,
    attachedTabs: attachedList,
    activeTab: activeTab && typeof activeTab.id === "number" ? tabSummary(activeTab) : null,
  };
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    switch (message?.action) {
      case "getStatus":
        return await buildPopupStatus();
      case "togglePause": {
        paused = !paused;
        if (paused) await detachAllTabs(true);
        emitStateChanged();
        updateBadge();
        return await buildPopupStatus();
      }
      case "attachActiveTab": {
        if (paused) throw new Error("Resume MindRoom Browser Control before attaching a tab.");
        const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!activeTab || typeof activeTab.id !== "number") throw new Error("No active tab found.");
        if (!isAttachableUrl(activeTab.url || activeTab.pendingUrl || "")) {
          throw new Error("This page cannot be attached.");
        }
        const targetInfo = await attachTabDebugger(activeTab.id);
        sendMessage({ t: "event", method: "extension.userAttachTab", params: [{ tabId: activeTab.id, targetInfo }] });
        return await buildPopupStatus();
      }
      case "detachTab":
        if (typeof message.tabId === "number") await detachTabDebugger(message.tabId, true);
        return await buildPopupStatus();
      case "detachAll":
        await detachAllTabs(true);
        return await buildPopupStatus();
      case "activatePeer":
        sendMessage({ t: "event", method: "extension.activatePeer", params: [] });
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
