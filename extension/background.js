importScripts("common.js");

// The popup closes as soon as it loses focus, so long jobs (downloading a PDF) run here.
chrome.runtime.onMessage.addListener((msg, sender, reply) => {
  (async () => {
    try {
      if (msg.type === "save-pdf") {
        const url = realPdfUrl(msg.url);
        const buf = await fetchPdf(url);
        const id = await uploadTmp(buf);
        const q = new URLSearchParams({ tmp: id, url, title: msg.title || "" });
        const target = (await serverUrl()) + "/new?" + q.toString();
        // replace the online PDF's tab with the save page (no extra tab)
        if (msg.tabId == null) {
          await chrome.tabs.create({ url: target });
        } else if (url.startsWith("file:")) {
          // local PDF: open the save page in its place, then close the file:// tab
          const old = await chrome.tabs.get(msg.tabId);
          await chrome.tabs.create({ url: target, index: old.index + 1, windowId: old.windowId, active: true });
          await chrome.tabs.remove(msg.tabId);
        } else {
          await chrome.tabs.update(msg.tabId, { url: target });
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
