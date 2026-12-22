// Shared by popup, options and background.
const DEFAULT_SERVER = "http://127.0.0.1:8765";

// Update check (the service asks GitHub, at most once a day unless forced). The message says how to update:
// git pull in the BibGallery folder, then ↻ (restarts the service and reloads the extension).
function updateHtml(u) {
  const commits = u.repo + "/commits/main";
  return `⬆ <b>BibGallery ${u.latest}</b> is out (this copy: ${u.current}). To update, run <code>git pull</code> in the BibGallery folder, then click <b>↻</b>. <a href="${commits}" target="_blank">What's new ↗</a>`;
}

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
// tabId: the tab showing it. Its own page fetches it first (the page's cookies and bot-check clearance,
// and the browser's cached copy, so an expired signed link still works); then the extension itself.
async function fetchPdf(url, tabId) {
  if (tabId != null) {
    const buf = await fetchInTab(tabId).catch(() => null);
    if (buf) return buf;
  }
  try {
    return await fetchPdfOnce(url);
  } catch (e) {
    for (const alt of pdfRewrites(url)) {
      const buf = await fetchPdfOnce(alt).catch(() => null);
      if (buf) return buf;
    }
    // ScienceDirect PDFs are pre-signed links that expire after 5 minutes: ask ScienceDirect for a fresh one
    const fresh = await sciencedirectFresh(url).catch(() => null);
    if (fresh) return fresh;
    throw e;
  }
}

const isPdfBuf = (buf) => new TextDecoder().decode(new Uint8Array(buf.slice(0, 1024))).includes("%PDF");

// Run in the tab (content-script world, so the request goes out as that page): fetch its own URL, preferring
// the cached copy; return it as base64 (results of executeScript must be JSON). If the tab is an HTML reader
// around a PDF (ACM / Wiley / T&F / SAGE "epdf", an <embed> or pdf.js iframe, …), try the PDF behind it.
async function fetchInTab(tabId) {
  if (!chrome.scripting) return null;
  const [res] = await chrome.scripting.executeScript({
    target: { tabId },
    func: async (cands) => {
      const get = async (url, cache) => {
        const r = await fetch(url, { credentials: "include", cache });
        if (!r.ok) return null;
        const b = new Uint8Array(await r.arrayBuffer());
        if (!new TextDecoder().decode(b.subarray(0, 1024)).includes("%PDF")) return null;
        let s = "";
        for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode.apply(null, b.subarray(i, i + 0x8000));
        return btoa(s);
      };
      const tried = new Set();
      for (const url of cands) {
        if (tried.has(url)) continue;
        tried.add(url);
        try { const b = (await get(url, "force-cache")) || (await get(url, "default")); if (b) return b; } catch {}
      }
      return null;
    },
    args: [await pdfCandidatesInTab(tabId)],
  });
  if (!res?.result) return null;
  const bin = atob(res.result), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return isPdfBuf(out.buffer) ? out.buffer : null;
}

// Publisher reader pages → the PDF itself (by URL pattern alone).
function pdfRewrites(url) {
  const out = [];
  try {
    const u = new URL(url);
    // Atypon sites (ACM, Wiley, Taylor & Francis, SAGE, …): /doi/epdf/…, /doi/reader/…, /doi/epub/… (SAGE's e-reader)
    // → /doi/pdf/… (Wiley: /doi/pdfdirect/…)
    const m = u.pathname.match(/^(.*\/doi\/)(?:epdf|epub|reader|full|abs)\/(.+)$/);
    if (m) out.push(u.origin + m[1] + "pdf/" + m[2], u.origin + m[1] + "pdfdirect/" + m[2]);
    // IEEE Xplore: stamp.jsp?arnumber=N is a frame around stampPDF/getPDF.jsp
    const ar = u.searchParams.get("arnumber");
    if (/(^|\.)ieeexplore\.ieee\.org$/.test(u.hostname) && ar) out.push(`${u.origin}/stampPDF/getPDF.jsp?tp=&arnumber=${ar}`);
    // GitHub file page github.com/<owner>/<repo>/blob/<ref>/<path>.pdf is an HTML viewer: the file itself is
    // …/raw/… on github.com (follows your sign-in, so private repos work too) or raw.githubusercontent.com
    const gh = u.hostname === "github.com" && u.pathname.match(/^\/([^/]+)\/([^/]+)\/blob\/(.+)$/);
    if (gh) out.push(`${u.origin}/${gh[1]}/${gh[2]}/raw/${gh[3]}`, `https://raw.githubusercontent.com/${gh[1]}/${gh[2]}/${gh[3]}`);
    // pdf.js-style viewers: viewer.html?file=<pdf>
    const f = u.searchParams.get("file");
    if (f) out.push(new URL(f, u).href);
  } catch {}
  return out;
}
const isReaderUrl = (url) => /\/doi\/(epdf|epub|reader)\/|ieeexplore\.ieee\.org\/stamp\/|[?&]file=[^&]*\.pdf/i.test(url);

// Look inside the tab for a PDF: an <embed>/<object>/<iframe> showing one, files the page's own reader has
// downloaded (largest first), and the citation_pdf_url meta tag most article pages carry.
async function pdfInfoInTab(tabId) {
  const none = { framed: [], loaded: [], meta: null };
  if (!chrome.scripting || tabId == null) return none;
  try {
    const [res] = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => {
        const abs = (s) => { try { return new URL(s, location.href).href; } catch { return null; } };
        const pdfish = /\.pdf\b|\/pdf\/|pdfdirect|getPDF|pdfft|[?&]file=/i;
        const framed = [];
        for (const el of document.querySelectorAll("embed, object, iframe")) {
          const s = el.getAttribute("src") || el.getAttribute("data") || "";
          if (!s || s.startsWith("about:")) continue;
          if (/pdf/i.test(el.getAttribute("type") || "") || pdfish.test(s)) framed.push(abs(s));
          try { const f = new URL(s, location.href).searchParams.get("file"); if (f) framed.push(abs(f)); } catch {}
        }
        const loaded = performance.getEntriesByType("resource")
          .filter((e) => !/\.(m?js|css|woff2?|ttf|otf|png|jpe?g|gif|svg|webp|ico|json|html?)(\?|#|$)/i.test(e.name)
                      && (pdfish.test(e.name) || (e.decodedBodySize || 0) > 100000))
          .sort((a, b) => (b.decodedBodySize || 0) - (a.decodedBodySize || 0))
          .slice(0, 4).map((e) => e.name);
        const m = document.querySelector('meta[name="citation_pdf_url"]');
        return { framed: framed.filter(Boolean), loaded, meta: m ? abs(m.content) : null };
      },
    });
    return res?.result || none;
  } catch { return none; }
}

// What a web page says about itself, for a new entry: Highwire/Google Scholar tags (citation_*), Dublin Core,
// schema.org JSON-LD, Open Graph / article tags, then the page title and URL. The values are raw; the new-entry
// page turns them into BibTeX.
async function pageMetaInTab(tabId) {
  const [res] = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => {
      const all = (sel) => [...document.querySelectorAll(sel)].map((m) => (m.content || "").trim()).filter(Boolean);
      const one = (...names) => {
        for (const n of names) {
          const v = all(`meta[name="${n}" i], meta[property="${n}" i]`)[0];
          if (v) return v;
        }
        return "";
      };
      // schema.org JSON-LD: the first Article-like object (also inside @graph)
      let ld = null;
      const kinds = /Article|Paper|Report|Thesis|Book|Chapter|BlogPosting|NewsArticle|WebPage|CreativeWork/i;
      for (const sc of document.querySelectorAll('script[type="application/ld+json"]')) {
        try {
          const j = JSON.parse(sc.textContent);
          const items = [j, ...(Array.isArray(j) ? j : []), ...(j["@graph"] || [])].filter((x) => x && typeof x === "object");
          const type = (x) => [].concat(x["@type"] || []).join(" ");
          const best = items.find((x) => kinds.test(type(x)) && !/WebPage/i.test(type(x)));
          if (best) { ld = best; break; }  // an article-like object wins over a generic WebPage
          ld = ld || items.find((x) => kinds.test(type(x))) || null;
        } catch {}
      }
      const names = (v) => [].concat(v || []).map((a) => (typeof a === "string" ? a : a?.name || [a?.givenName, a?.familyName].filter(Boolean).join(" "))).filter(Boolean);
      const ldPub = ld?.publisher ? (typeof ld.publisher === "string" ? ld.publisher : ld.publisher.name) : "";
      let authors = all('meta[name="citation_author" i]');
      if (!authors.length) authors = all('meta[name="dc.creator" i], meta[name="DC.creator" i]');
      if (!authors.length) authors = names(ld?.author);
      if (!authors.length) authors = all('meta[name="author" i], meta[property="article:author" i]').filter((a) => !/^https?:/.test(a));
      const text = (document.body?.innerText || "").slice(0, 20000);
      const doi = one("citation_doi", "dc.identifier", "prism.doi", "bepress_citation_doi")
        || (text.match(/\b(?:doi\.org\/|doi:\s*)(10\.\d{4,9}\/[^\s"<>]+)/i) || [])[1] || "";
      return {
        url: location.href,
        title: one("citation_title", "dc.title", "og:title", "twitter:title") || ld?.headline || ld?.name || document.title,
        authors,
        date: one("citation_publication_date", "citation_date", "citation_online_date", "dc.date", "prism.publicationDate",
                  "article:published_time", "datePublished") || ld?.datePublished || ld?.dateCreated || "",
        journal: one("citation_journal_title", "prism.publicationName"),
        conference: one("citation_conference_title"),
        book: one("citation_inbook_title", "citation_book_title"),
        institution: one("citation_dissertation_institution", "citation_technical_report_institution"),
        report: !!one("citation_technical_report_number", "citation_technical_report_institution"),
        thesis: !!one("citation_dissertation_institution"),
        volume: one("citation_volume", "prism.volume"), issue: one("citation_issue", "prism.number"),
        firstpage: one("citation_firstpage", "prism.startingPage"), lastpage: one("citation_lastpage", "prism.endingPage"),
        publisher: one("citation_publisher", "dc.publisher") || ldPub,
        site: one("og:site_name", "application-name") || location.hostname.replace(/^www\./, ""),
        doi, arxiv: one("citation_arxiv_id"),
        abstract: one("citation_abstract", "dc.description", "description", "og:description") || ld?.description || "",
        pdf: one("citation_pdf_url"),
      };
    },
  });
  return res?.result || null;
}

async function pdfCandidatesInTab(tabId) {
  const tab = await chrome.tabs.get(tabId).catch(() => null);
  const self = realPdfUrl(tab?.url || "");
  const info = await pdfInfoInTab(tabId);
  return [self, ...pdfRewrites(self), ...info.framed, ...info.loaded, info.meta].filter((u) => u && /^https?:|^file:/.test(u));
}

async function fetchPdfOnce(url) {
  const r = await fetch(url, { credentials: "include" });
  if (!r.ok) throw new Error(`Download failed: HTTP ${r.status}` + (r.status === 403 ? " (the link may have expired: reload the PDF and try again)" : ""));
  const buf = await r.arrayBuffer();
  const head = new TextDecoder().decode(new Uint8Array(buf.slice(0, 1024)));
  if (!head.includes("%PDF")) throw new Error("This tab is not a PDF (or the site returned an HTML page). Open the PDF itself and try again.");
  return buf;
}

// pdf.sciencedirectassets.com/…/main.pdf?…&pii=S…: the signed link has expired. Open the article's /pdfft link
// in a background tab (a real page visit passes ScienceDirect's bot check, which a plain fetch does not);
// it redirects to a newly signed sciencedirectassets link, which is downloaded at once; the tab is closed.
async function sciencedirectFresh(url) {
  const u = new URL(url);
  if (!/(^|\.)sciencedirect(assets)?\.com$/.test(u.hostname) || !chrome.tabs) return null;
  const pii = u.searchParams.get("pii") || (u.pathname.match(/\/pii\/(S[0-9X]{16})/i) || [])[1];
  if (!pii) return null;
  const tab = await chrome.tabs.create({ url: `https://www.sciencedirect.com/science/article/pii/${pii}/pdfft?isDTMRedirect=true`, active: false });
  // wait until it has landed on the PDF (and loaded it), then read it there as with the original tab
  try {
    const fresh = await new Promise((resolve) => {
      const done = (v) => { clearTimeout(t); chrome.tabs.onUpdated.removeListener(on); resolve(v); };
      const on = (id, info, t2) => {
        const now = info.url || t2.url || "";
        if (id === tab.id && t2.status === "complete" && /^https:\/\/pdf\.sciencedirectassets\.com\//.test(now)) done(now);
      };
      const t = setTimeout(() => done(null), 25000);
      chrome.tabs.onUpdated.addListener(on);
    });
    if (!fresh) return null;
    return (await fetchInTab(tab.id).catch(() => null)) || await fetchPdfOnce(realPdfUrl(fresh));
  } finally {
    chrome.tabs.remove(tab.id).catch(() => {});
  }
}

// Chrome's PDF viewer for an http(s) PDF can show a different URL; unwrap known wrappers.
function realPdfUrl(url) {
  try {
    const u = new URL(url);
    if (u.protocol === "chrome-extension:" && u.searchParams.get("src")) return u.searchParams.get("src");
  } catch {}
  return url;
}

// Restart the local service (it re-execs itself with the code on disk), wait until the new process
// answers, then reload this extension. `reopen`: an extension page to open again after the reload
// (reloading closes every extension page). `report(text)`: progress messages.
async function restartAndReload(report = () => {}, reopen = null) {
  let before = null;
  try { before = (await api("status")).started; } catch {}
  if (before == null) {
    report("Service not reachable; reloading the extension only…");
  } else {
    report("Restarting service…");
    await apiPost("restart", {});  // refuses (throws) if the server code has a syntax error
    const t0 = Date.now();
    for (;;) {
      await new Promise((r) => setTimeout(r, 700));
      const st = await api("status").catch(() => null);
      if (st && st.started !== before) break;
      if (Date.now() - t0 > 30000) throw new Error("The service did not come back within 30 s. Check the log (mac: ~/Library/Logs/bibgallery.log; Windows: server/state/service-win.log).");
    }
    report("Service restarted. Reloading the extension…");
  }
  if (reopen) await chrome.storage.local.set({ reopen });
  await new Promise((r) => setTimeout(r, 300));
  chrome.runtime.reload();
}
