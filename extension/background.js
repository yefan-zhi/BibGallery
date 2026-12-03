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
chrome.runtime.onInstalled.addListener(() => chrome.action.setBadgeText({ text: "" }));
chrome.runtime.onStartup.addListener(() => chrome.action.setBadgeText({ text: "" }));
chrome.storage.local.remove("cleanupLast");
chrome.storage.sync.remove("cleanupReminder");
