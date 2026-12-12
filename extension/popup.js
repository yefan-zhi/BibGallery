const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function button(label, primary, onclick) {
  const b = document.createElement("button");
  b.textContent = label; if (primary) b.className = "primary";
  b.onclick = async () => {
    b.disabled = true; const old = b.textContent; b.textContent = "Working…";
    try { await onclick(); } catch (e) { msg(e.message, true); }
    b.disabled = false; b.textContent = old;
  };
  $("#actions").appendChild(b); $("#actions").hidden = false;
  return b;
}
function msg(text, bad) {
  let m = $("#actions .msg");
  if (!m) { m = document.createElement("div"); m.className = "msg"; $("#actions").appendChild(m); }
  $("#actions").hidden = false;
  m.textContent = text; m.classList.toggle("bad", !!bad);
}
const send = (m) => new Promise((res) => chrome.runtime.sendMessage(m, res));

async function init() {
  const base = await serverUrl();
  $("#tools").onclick = () => chrome.runtime.openOptionsPage();
  $("#restart").onclick = async () => {
    $("#status").textContent = "Restarting…";
    try { await restartAndReload((t) => ($("#status").textContent = t)); }
    catch (e) { $("#status").innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  };
  $("#newentry").onclick = () => openServer("/new");
  $("#q").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.value.trim()) openServer("/search?q=" + encodeURIComponent(e.target.value.trim())); });
  let timer, seq = 0;
  const syncClear = () => ($("#qclear").hidden = !$("#q").value);
  $("#q").addEventListener("input", syncClear);
  $("#qclear").onclick = () => { $("#q").value = ""; syncClear(); $("#q").dispatchEvent(new Event("input")); $("#q").focus(); };
  $("#q").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const q = $("#q").value.trim(), my = ++seq;
      if (!q) return ($("#results").innerHTML = "");
      const res = await api("search?q=" + encodeURIComponent(q)).catch(() => []);
      if (my !== seq) return;
      $("#results").innerHTML = res.slice(0, 10).map((v, i) => `<a data-i="${i}"><b>${esc(v.key)}</b><span>${esc(v.title)}</span></a>`).join("")
        + (res.length > 10 ? `<div class="more">${res.length - 10} more — press Enter for all</div>` : "")
        + (!res.length ? '<div class="more">No matches</div>' : "");
      $("#results").onclick = (e) => {
        const a = e.target.closest("a[data-i]"); if (!a) return;
        const v = res[+a.dataset.i];
        openServer(v.pdf ? "/view/" + encodeURIComponent(v.category) + "/" + encodeURIComponent(v.pdf)
                         : "/c/" + encodeURIComponent(v.category) + "#" + encodeURIComponent(v.theme));
      };
    }, 150);
  });
  setTimeout(() => $("#q").focus(), 50);

  $("#landing").onclick = () => openServer("/");
  $("#pages").onclick = (e) => { const a = e.target.closest("a[data-p]"); if (a) openServer(a.dataset.p); };
  let st;
  const status = (html) => { $("#status").innerHTML = html; $("#status-sec").hidden = false; };
  try {
    st = await api("status");
  } catch {
    $("#dot").title = "Not running";
    status(`<span class="bad">● Service not running at ${esc(base)}</span><br>Start it with <code>server/start_mac.command</code> (mac) or <code>server\\start_win.bat</code> (win), or install autostart (see README).`);
    $("#actions").remove(); $("#nav-sec").hidden = true;
    return;
  }
  $("#dot").classList.toggle("on", !!st.writable);
  $("#dot").title = st.writable ? "Connected · writer" : "Connected · read-only";
  const warn = (st.writable ? "" : `<span class="bad">● Read-only</span> — ${esc(st.lock?.host)} holds the writer lock (Tools → take over)`)
    + (st.migrated ? "" : `${st.writable ? "" : "<br>"}<span class="bad">Library/ folder not created yet</span>`);
  // a newer version on GitHub (checked once a day), or new code on disk the extension has not loaded yet
  const ext = chrome.runtime.getManifest().version;
  const notes = [warn];
  if (st.app_version && ext !== st.app_version) notes.push(`The extension is ${esc(ext)}, the service ${esc(st.app_version)}: click <b>↻</b> to reload the extension.`);
  if (notes.some(Boolean)) status(notes.filter(Boolean).join("<br>"));
  api("update").then((u) => {
    if (!u.enabled || !u.newer) return;
    status(($("#status").innerHTML && !$("#status-sec").hidden ? $("#status").innerHTML + "<br>" : "") + updateHtml(u));
  }).catch(() => {});
  $("#total").textContent = st.categories.reduce((n, c) => n + (c.entries || 0), 0);
  // starred categories first, a star on their left (the column only when some are starred: names stay aligned)
  const cats = [...st.categories].sort((a, b) => !!b.star - !!a.star || a.name.localeCompare(b.name));
  const anyStar = cats.some((c) => c.star);
  $("#cats").innerHTML = cats.map((c) => `<a data-c="${esc(c.name)}">${anyStar ? `<i class="st">${c.star ? "★" : ""}</i>` : ""}<b class="nm">${esc(c.name.replace(/-/g, " "))}</b><span>${c.entries}</span></a>`).join("");
  $("#cats").onclick = (e) => { const a = e.target.closest("a[data-c]"); if (a) openServer("/c/" + encodeURIComponent(a.dataset.c)); };

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = realPdfUrl(tab?.url || "");
  if (url.startsWith(base + "/static/pdfjs/")) {
    msg(`You're in the BibGallery reader: use ✂ Snip (bottom right) or ${/Mac/.test(navigator.platform) ? "⌥S" : "Alt+S"} to screenshot a region.`);
  } else if (url.startsWith("file://")) {
    if (!/\.pdf(?:$|[?#])/i.test(url)) return;  // not a PDF: no first section
    const r = await api("resolve-file?path=" + encodeURIComponent(url));
    if (r.in_library && r.key) {
      const rel = r.category + "/" + r.file;
      button("✂ Open in BibGallery reader (region snip)", true, () => openServer("/view/" + rel.split("/").map(encodeURIComponent).join("/")));
      button("📷 Capture visible area → crop & save", false, async () => {
        const res = await send({ type: "capture", windowId: tab.windowId, pdf: rel });
        if (!res.ok) throw new Error(res.error);
        window.close();
      });
      msg(`${r.key} · ${r.category}`);
    } else if (r.in_library) {
      msg("This PDF is in the library folder but not linked to any entry. Use Tools → Library clean up.", true);
    } else {
      const allowed = await chrome.extension.isAllowedFileSchemeAccess();
      if (!allowed) return msg("To import local PDFs, enable “Allow access to file URLs” for BibGallery in chrome://extensions.", true);
      button("⬇ Import this local PDF into the library", true, () => savePdf(tab, url));
    }
  } else if (/^https?:/.test(url)) {
    // a PDF by its URL, or else by what the server says it is (a quick HEAD request)
    // or a reader page around one (ACM / Wiley / T&F "epdf", IEEE stamp, an embedded PDF viewer)
    // a PDF by its URL: known at once
    if (/\.pdf(?:$|[?#])|\/pdf\/|\/pdf$|pdfft/i.test(url) || isReaderUrl(url)) return button("⬇ Save this PDF to the library", true, () => savePdf(tab, url));
    if (url.startsWith(base + "/")) return;  // BibGallery's own pages
    // any other web page: the button shows at once (white: red is for a PDF); the page is read only when it is clicked
    const page = button("＋ Add this page to the library", false, () => savePage(tab));
    // meanwhile: is it a PDF after all (a quick HEAD request), or a page around one (embedded viewer,
    // ACM / Wiley / T&F reader, citation_pdf_url)? Then saving the PDF comes first.
    const pdfFirst = (label) => {
      const b = button(label, true, () => savePdf(tab, url));
      $("#actions").prepend(b);
    };
    if (await servesPdf(url)) { page.remove(); return pdfFirst("⬇ Save this PDF to the library"); }
    const info = await pdfInfoInTab(tab.id);
    if (info.framed.length) pdfFirst("⬇ Save the PDF shown on this page");
    else if (info.meta) pdfFirst("⬇ Save this article's PDF to the library");
  }
}

async function servesPdf(url) {
  try {
    const r = await fetch(url, { method: "HEAD", credentials: "include", signal: AbortSignal.timeout(1500) });
    return /application\/(x-)?pdf/i.test(r.headers.get("content-type") || "");
  } catch { return false; }
}

async function savePdf(tab, url) {
  msg("Downloading PDF…");
  const res = await send({ type: "save-pdf", url, title: tab.title, tabId: tab.id });
  if (!res.ok) throw new Error(res.error);
  window.close();
}

async function savePage(tab) {
  const meta = await pageMetaInTab(tab.id);
  if (!meta) throw new Error("Could not read this page.");
  const id = await uploadTmp(new Blob([JSON.stringify(meta)], { type: "application/json" }));
  const q = new URLSearchParams({ page: id, url: meta.url, title: meta.title || tab.title || "" });
  await chrome.tabs.create({ url: (await serverUrl()) + "/new?" + q.toString(), index: tab.index + 1, active: true });
  window.close();
}

// Chrome caps the popup at 600px tall. The category list takes what is left, and scrolls on its own,
// so the search box and the buttons below it always stay in view. Refitted whenever the content changes.
const POPUP_MAX = 600;
function fitCats() {
  const cats = $("#cats");
  cats.style.maxHeight = "none";
  const total = Math.ceil(document.body.getBoundingClientRect().height);
  if (total <= POPUP_MAX) return;  // everything fits: no cap, so the list never scrolls by a rounding pixel
  const others = total - Math.floor(cats.getBoundingClientRect().height);
  cats.style.maxHeight = Math.max(60, POPUP_MAX - others) + "px";
}
new MutationObserver(() => requestAnimationFrame(fitCats))  // style changes (ours) are not watched: no loop
  .observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["hidden"] });

init();
