export const TAB_OWNERSHIP_STORAGE_KEY = "mindroomTabOwnership";
export const INSTANCE_ID_STORAGE_KEY = "mindroomInstanceId";
export const RELOAD_HANDOFF_STORAGE_KEY = "mindroomReloadHandoff";

// A worker restart keeps session storage; an extension reload restores it from local storage.
export function storedReloadState(session, handoff) {
  const ownership = session?.[TAB_OWNERSHIP_STORAGE_KEY];
  return {
    ownership: ownership && typeof ownership === "object" ? ownership : handoff,
    instanceId: session?.[INSTANCE_ID_STORAGE_KEY] ?? handoff?.instanceId,
  };
}
