importScripts("common.js");

// The popup closes as soon as it loses focus, so long jobs (downloading a PDF) run here.
chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (msg.type !== "save-pdf" && msg.type !== "capture") return; // others have their own listener
  (async () => {
    try {
      if (msg.type === "save-pdf") {
        const url = realPdfUrl(msg.url);
        const buf = await fetchPdf(url, msg.tabId);
        const id = await uploadTmp(buf);
        const q = new URLSearchParams({ tmp: id, url, title: msg.title || "" });
        const target = (await serverUrl()) + "/new?" + q.toString();
        // the save page opens right after the PDF's tab, which stays open
        const old = msg.tabId == null ? null : await chrome.tabs.get(msg.tabId).catch(() => null);
        await chrome.tabs.create(old ? { url: target, index: old.index + 1, windowId: old.windowId, active: true } : { url: target });
        reply({ ok: true });
      } else if (msg.type === "capture") {
        const dataUrl = await chrome.tabs.captureVisibleTab(msg.windowId, { format: "png" });
        const blob = await (await fetch(dataUrl)).blob();
        const id = await uploadTmp(blob);
        await openServer("/crop?" + new URLSearchParams({ tmp: id, pdf: msg.pdf }).toString());
        reply({ ok: true });
      }
    } catch (e) {
      reply({ ok: false, error: e.message });
    }
  })();
  return true; // async reply
});

// After "Restart service & reload extension": open the page the button was on again.
chrome.runtime.onInstalled.addListener(async () => {
  const { reopen } = await chrome.storage.local.get("reopen");
  if (!reopen) return;
  await chrome.storage.local.remove("reopen");
  chrome.tabs.create({ url: reopen });
});

// The daily clean-up check (alarm, notification, count on the toolbar icon) was removed: clear a count
// it may have left on the icon. Library clean up checks when its page opens.
chrome.storage.local.remove("cleanupLast");
chrome.storage.sync.remove("cleanupReminder");

// Update reminder without opening anything: the service asks GitHub at most once a day (setting check_updates);
// this asks the service on browser start, on install / reload and every 6 hours. A newer version: "↑" on the
// toolbar icon (until updated) and one system notification per version; clicking it opens the Updates section.
async function checkUpdate() {
  let u;
  try { u = await api("update"); } catch { return; }  // service not running: try again later
  const show = u.enabled && u.newer;
  await chrome.action.setBadgeText({ text: show ? "↑" : "" });
  if (!show) return chrome.action.setTitle({ title: "BibGallery" });
  await chrome.action.setBadgeBackgroundColor({ color: "#D0121B" });
  await chrome.action.setTitle({ title: `BibGallery ${u.latest} is out (this copy: ${u.current})` });
  const { notifiedVersion } = await chrome.storage.local.get("notifiedVersion");
  if (notifiedVersion === u.latest) return;
  await chrome.storage.local.set({ notifiedVersion: u.latest });
  chrome.notifications.create("bg-update", {
    type: "basic", iconUrl: "icons/icon128.png", title: `BibGallery ${u.latest} is out`,
    message: `This copy: ${u.current}. To update, run git pull in the BibGallery folder, then click ↻ in Tools.`,
    buttons: [{ title: "How to update" }, { title: "What's new" }],
  });
}
const openUpdates = () => chrome.tabs.create({ url: chrome.runtime.getURL("options.html#updatesec") });
chrome.notifications.onClicked.addListener((id) => { if (id === "bg-update") { openUpdates(); chrome.notifications.clear(id); } });
chrome.notifications.onButtonClicked.addListener(async (id, i) => {
  if (id !== "bg-update") return;
  if (i === 0) openUpdates();
  else chrome.tabs.create({ url: (await api("update").catch(() => ({ repo: "https://github.com/yefan-zhi/BibGallery" }))).repo + "/commits/main" });
  chrome.notifications.clear(id);
});
// created once (the worker restarts often; creating it again each time would keep pushing it back)
chrome.alarms.get("bg-update").then((a) => a || chrome.alarms.create("bg-update", { delayInMinutes: 1, periodInMinutes: 360 }));
chrome.alarms.onAlarm.addListener((a) => { if (a.name === "bg-update") checkUpdate(); });
chrome.runtime.onInstalled.addListener(checkUpdate);
chrome.runtime.onStartup.addListener(checkUpdate);
