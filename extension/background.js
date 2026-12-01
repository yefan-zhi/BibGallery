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
        // replace the online PDF's tab with the save page (no extra tab)
        if (msg.tabId == null) {
          await chrome.tabs.create({ url: target });
        } else {
          // close the PDF tab and open the save page in its place (online and local PDFs alike)
          const old = await chrome.tabs.get(msg.tabId);
          await chrome.tabs.create({ url: target, index: old.index + 1, windowId: old.windowId, active: true });
          await chrome.tabs.remove(msg.tabId).catch(() => {});
        }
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

// ------------------------------------------------------------ daily clean-up check
// Every 24 h: scan Library/ for files no bib links (and entries with several PDFs, misnamed PDFs). If there are any,
// show a notification (click opens the clean-up page) and a count on the toolbar icon.
const CLEANUP_ALARM = "cleanup-check";
const CLEANUP_PAGE = chrome.runtime.getURL("cleanup.html");

async function scheduleCleanup() {
  const { cleanupReminder = true } = await chrome.storage.sync.get("cleanupReminder");
  if (!cleanupReminder) return chrome.alarms.clear(CLEANUP_ALARM);
  if (!(await chrome.alarms.get(CLEANUP_ALARM))) {
    chrome.alarms.create(CLEANUP_ALARM, { delayInMinutes: 1, periodInMinutes: 24 * 60 });
  }
}

// returns {files, multi} or null when the service is not reachable; notify=false only refreshes the badge
async function cleanupCheck(notify = true) {
  let r;
  try { r = await api("cleanup"); } catch { return null; }
  const files = r.items.filter((it) => it.kind !== "multipdf" && it.kind !== "badname").length;
  const multi = r.items.filter((it) => it.kind === "multipdf").length;
  const names = r.items.filter((it) => it.kind === "badname").length;
  const n = files + multi + names;
  await chrome.action.setBadgeBackgroundColor({ color: "#D0121B" });
  await chrome.action.setBadgeText({ text: n ? String(n) : "" });
  await chrome.storage.local.set({ cleanupLast: { at: Date.now(), files, multi, names } });
  if (notify && n) {
    const parts = [];
    if (files) parts.push(`${files} file${files === 1 ? "" : "s"} or folder${files === 1 ? "" : "s"} in Library/ not linked from any bib`);
    if (names) parts.push(`${names} entr${names === 1 ? "y has" : "ies have"} files not named “<key> <Title>”`);
    if (multi) parts.push(`${multi} entr${multi === 1 ? "y links" : "ies link"} more than one PDF`);
    chrome.notifications.create(CLEANUP_ALARM, {
      type: "basic", iconUrl: "icons/icon128.png", title: "BibGallery: folders need a clean-up",
      message: parts.join("; ") + ".", contextMessage: "Click to open Clean up folders", priority: 1,
    });
  }
  return { files, multi, names };
}

chrome.alarms.onAlarm.addListener((a) => { if (a.name === CLEANUP_ALARM) cleanupCheck(true); });
chrome.notifications.onClicked.addListener(async (id) => {
  if (id !== CLEANUP_ALARM) return;
  chrome.notifications.clear(id);
  const [tab] = await chrome.tabs.query({ url: CLEANUP_PAGE });
  if (tab) { chrome.tabs.update(tab.id, { active: true }); chrome.windows.update(tab.windowId, { focused: true }); }
  else chrome.tabs.create({ url: CLEANUP_PAGE });
});
chrome.runtime.onInstalled.addListener(scheduleCleanup);
chrome.runtime.onStartup.addListener(scheduleCleanup);
chrome.storage.onChanged.addListener((ch, area) => {
  if (area === "sync" && "cleanupReminder" in ch) scheduleCleanup();
});
chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  if (msg.type !== "cleanup-check") return;
  cleanupCheck(msg.notify !== false).then(reply);
  return true;
});
