// Shared by popup, options and background.
const DEFAULT_SERVER = "http://127.0.0.1:8765";

async function serverUrl() {
  const { server } = await chrome.storage.sync.get({ server: DEFAULT_SERVER });
  return server.replace(/\/+$/, "");
}

async function api(path, opts = {}) {
  const base = await serverUrl();
  const r = await fetch(base + "/api/" + path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const apiPost = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

async function openServer(path) {
  chrome.tabs.create({ url: (await serverUrl()) + path });
}

async function uploadTmp(data) {
  return (await api("tmp", { method: "POST", body: data })).id;
}

// Download the PDF shown in a tab (uses the browser session, so institutional access works).
async function fetchPdf(url) {
  const r = await fetch(url, { credentials: "include" });
  if (!r.ok) throw new Error(`Download failed: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  const head = new TextDecoder().decode(new Uint8Array(buf.slice(0, 1024)));
  if (!head.includes("%PDF")) throw new Error("This tab is not a PDF (or the site returned an HTML page). Open the PDF itself and try again.");
  return buf;
}

// Chrome's PDF viewer for an http(s) PDF can show a different URL; unwrap known wrappers.
function realPdfUrl(url) {
  try {
    const u = new URL(url);
    if (u.protocol === "chrome-extension:" && u.searchParams.get("src")) return u.searchParams.get("src");
  } catch {}
  return url;
}
